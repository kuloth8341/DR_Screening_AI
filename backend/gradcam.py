"""Grad-CAM and Grad-CAM++ explainability for EfficientNet-B0 retinal screening."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from backend.preprocessing import IMAGE_SIZE, load_image_rgb, preprocess_rgb_image
from backend.schemas import DR_CLASS_LABELS


@dataclass(frozen=True)
class GradCAMArtifacts:
    method: str
    target_class: int
    target_label: str
    heatmap: np.ndarray
    overlay_path: Path
    side_by_side_path: Path


def _disable_inplace_activations(model: nn.Module) -> None:
    """Prevent inplace activation errors during backward gradient hooks."""
    for module in model.modules():
        if hasattr(module, "inplace") and isinstance(module.inplace, bool):
            module.inplace = False


class RetinalGradCAM:
    """Computes Grad-CAM and Grad-CAM++ attention maps on target conv layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        _disable_inplace_activations(self.model)

    def compute_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        method: str = "gradcam++",
    ) -> Tuple[np.ndarray, int]:
        """Compute normalized [0, 1] CAM heatmap and resolved target class index."""
        method_norm = method.strip().lower()
        if method_norm not in {"gradcam", "gradcam++"}:
            raise ValueError("method must be 'gradcam' or 'gradcam++'")

        activations_holder: list[torch.Tensor] = []
        gradients_holder: list[torch.Tensor] = []

        def _forward_hook(_module, _inp, output):
            activations_holder.append(output)

            def _tensor_grad_hook(grad: torch.Tensor):
                gradients_holder.append(grad)

            output.register_hook(_tensor_grad_hook)

        handle = self.target_layer.register_forward_hook(_forward_hook)
        try:
            self.model.eval()
            self.model.zero_grad(set_to_none=True)

            inp = input_tensor.clone().detach().requires_grad_(True)
            logits = self.model(inp)
            if target_class is None:
                resolved_class = int(torch.argmax(logits, dim=1).item())
            else:
                resolved_class = int(target_class)

            score = logits[0, resolved_class]
            score.backward()

            if not activations_holder or not gradients_holder:
                raise RuntimeError("Failed to capture activations or gradients for CAM.")

            acts = activations_holder[0].detach()[0]  # (C, H, W)
            grads = gradients_holder[0].detach()[0]  # (C, H, W)

            if method_norm == "gradcam":
                weights = grads.mean(dim=(1, 2))  # (C,)
                cam = torch.sum(weights.view(-1, 1, 1) * acts, dim=0)
            else:
                grads_sq = grads.pow(2)
                grads_cube = grads.pow(3)
                spatial_sum = torch.sum(acts * grads_cube, dim=(1, 2), keepdim=True)
                denom = 2.0 * grads_sq + spatial_sum + 1e-8
                alpha = torch.where(grads != 0, grads_sq / denom, torch.zeros_like(grads))
                positive_grads = torch.relu(grads)
                weights = torch.sum(alpha * positive_grads, dim=(1, 2))
                cam = torch.sum(weights.view(-1, 1, 1) * acts, dim=0)

            cam = torch.relu(cam).cpu().numpy().astype(np.float32)
            max_val = float(cam.max())
            if max_val > 1e-8:
                cam = (cam - float(cam.min())) / max(max_val - float(cam.min()), 1e-8)
            else:
                cam = np.zeros_like(cam, dtype=np.float32)

            return cam, resolved_class
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)


def overlay_heatmap_on_rgb(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    """Resize CAM heatmap to image size and blend JET colormap onto RGB image."""
    h, w = original_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(original_rgb, 1.0 - alpha, colored_rgb, alpha, 0)
    return blended


def save_side_by_side_figure(
    original_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    output_path: Path,
    method: str,
    target_label: str,
) -> Path:
    """Create and save a side-by-side comparison image with explainability disclaimer."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), facecolor="#0b1628")

    axes[0].imshow(original_rgb)
    axes[0].set_title("Original Retinal Image", color="#f8fafc", fontsize=11, pad=10)
    axes[0].axis("off")

    axes[1].imshow(overlay_rgb)
    axes[1].set_title(
        f"{method.upper()} Attention ({target_label})",
        color="#38bdf8",
        fontsize=11,
        pad=10,
    )
    axes[1].axis("off")

    fig.text(
        0.5,
        0.02,
        "Note: Heatmaps indicate model attention regions only; they are not clinical proof or causal evidence.",
        ha="center",
        va="bottom",
        color="#cbd5e1",
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(output_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def generate_gradcam_explanation(
    model: nn.Module,
    target_layer: nn.Module,
    image_path: str | Path,
    output_dir: str | Path,
    file_stem: str,
    device: torch.device,
    method: str = "gradcam++",
    target_class: Optional[int] = None,
    input_size: int = IMAGE_SIZE,
) -> GradCAMArtifacts:
    """Generate and save Grad-CAM / Grad-CAM++ overlay and side-by-side images."""
    original_rgb = load_image_rgb(image_path)
    _, tensor = preprocess_rgb_image(original_rgb, size=input_size)
    batch_tensor = tensor.unsqueeze(0).to(device)

    explainer = RetinalGradCAM(model=model, target_layer=target_layer)
    heatmap, resolved_class = explainer.compute_heatmap(
        batch_tensor, target_class=target_class, method=method
    )
    target_label = DR_CLASS_LABELS.get(resolved_class, f"Class {resolved_class}")

    overlay_rgb = overlay_heatmap_on_rgb(original_rgb, heatmap)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    method_tag = method.replace("+", "plus")
    overlay_path = out_root / f"{file_stem}_{method_tag}_overlay.png"
    side_by_side_path = out_root / f"{file_stem}_{method_tag}_comparison.png"

    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(overlay_path), overlay_bgr)

    save_side_by_side_figure(
        original_rgb=original_rgb,
        overlay_rgb=overlay_rgb,
        output_path=side_by_side_path,
        method=method,
        target_label=target_label,
    )

    return GradCAMArtifacts(
        method=method.strip().lower(),
        target_class=resolved_class,
        target_label=target_label,
        heatmap=heatmap,
        overlay_path=overlay_path,
        side_by_side_path=side_by_side_path,
    )
