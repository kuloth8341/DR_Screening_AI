"""Tests for Grad-CAM and Grad-CAM++ heatmap generation."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from backend.gradcam import generate_gradcam_explanation
from model.model_architecture import DiabeticRetinopathyClassifier


@pytest.mark.parametrize("method", ["gradcam", "gradcam++"])
def test_gradcam_and_gradcam_plus_plus_generation(tmp_path: Path, method: str):
    img_path = tmp_path / "fundus.png"
    arr = np.random.default_rng(11).integers(20, 220, size=(256, 256, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    model = DiabeticRetinopathyClassifier(num_classes=5, pretrained=False)
    device = torch.device("cpu")
    model.to(device)

    artifacts = generate_gradcam_explanation(
        model=model,
        target_layer=model.target_gradcam_layer,
        image_path=img_path,
        output_dir=tmp_path / "gradcam_out",
        file_stem="test_case",
        device=device,
        method=method,
        target_class=2,
    )

    assert artifacts.method == method
    assert artifacts.target_class == 2
    assert artifacts.heatmap.ndim == 2
    assert float(artifacts.heatmap.min()) >= 0.0
    assert float(artifacts.heatmap.max()) <= 1.0 + 1e-6
    assert artifacts.overlay_path.is_file()
    assert artifacts.side_by_side_path.is_file()
