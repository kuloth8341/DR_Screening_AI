"""EfficientNet-B0 transfer-learning architecture and checkpoint utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from backend.preprocessing import IMAGE_SIZE
from backend.schemas import DR_CLASS_LABELS, MODEL_NOT_TRAINED_MESSAGE


NUM_CLASSES = 5
ARCHITECTURE_NAME = "efficientnet_b0"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs" / "checkpoints" / "efficientnet_b0_dr.pth"
)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Select NVIDIA CUDA device when compatible and available, else CPU."""
    if prefer_gpu and torch.cuda.is_available():
        try:
            capability = torch.cuda.get_device_capability(0)
            if capability[0] >= 3:
                return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DiabeticRetinopathyClassifier(nn.Module):
    """EfficientNet-B0 backbone with 5-class DR research classification head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        self.num_classes = num_classes

    @property
    def target_gradcam_layer(self) -> nn.Module:
        """Last convolutional feature block used by Grad-CAM and Grad-CAM++."""
        return self.backbone.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def resolve_checkpoint_path(checkpoint_path: Optional[str | Path] = None) -> Path:
    if checkpoint_path is not None:
        return Path(checkpoint_path)
    env_path = os.environ.get("DR_MODEL_CHECKPOINT_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_CHECKPOINT_PATH


def save_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    epoch: int,
    model_version: str,
    val_metrics: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a verified trained model checkpoint."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "architecture": ARCHITECTURE_NAME,
        "num_classes": NUM_CLASSES,
        "class_labels": DR_CLASS_LABELS,
        "input_size": IMAGE_SIZE,
        "model_version": model_version,
        "epoch": int(epoch),
        "seed": int(seed),
        "is_trained": True,
        "val_metrics": val_metrics or {},
        "model_state_dict": model.state_dict(),
    }
    if extra_metadata:
        payload["extra_metadata"] = extra_metadata
    torch.save(payload, path)
    return path


def load_trained_model(
    checkpoint_path: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
) -> Tuple[DiabeticRetinopathyClassifier, Dict[str, Any]]:
    """Load a trained EfficientNet-B0 checkpoint.

    Raises FileNotFoundError or ValueError if no valid trained checkpoint exists,
    preventing silent fallback to random/untrained weights.
    """
    resolved = resolve_checkpoint_path(checkpoint_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"{MODEL_NOT_TRAINED_MESSAGE} (Missing checkpoint at {resolved})"
        )

    target_device = device or get_device()
    checkpoint = torch.load(resolved, map_location=target_device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"{MODEL_NOT_TRAINED_MESSAGE} (Invalid checkpoint format at {resolved})"
        )
    if not checkpoint.get("is_trained", False):
        raise ValueError(
            f"{MODEL_NOT_TRAINED_MESSAGE} (Checkpoint at {resolved} is not marked trained)"
        )

    num_classes = int(checkpoint.get("num_classes", NUM_CLASSES))
    if num_classes != NUM_CLASSES:
        raise ValueError(
            f"Checkpoint num_classes={num_classes} does not match expected {NUM_CLASSES}."
        )

    model = DiabeticRetinopathyClassifier(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()

    metadata = {
        "architecture": checkpoint.get("architecture", ARCHITECTURE_NAME),
        "num_classes": num_classes,
        "input_size": int(checkpoint.get("input_size", IMAGE_SIZE)),
        "model_version": str(checkpoint.get("model_version", "efficientnet_b0_trained")),
        "epoch": checkpoint.get("epoch"),
        "seed": checkpoint.get("seed"),
        "val_metrics": checkpoint.get("val_metrics", {}),
        "checkpoint_path": str(resolved),
    }
    return model, metadata
