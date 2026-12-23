"""Tests for consistent retinal image preprocessing."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from backend.preprocessing import (
    IMAGE_SIZE,
    denormalize_tensor,
    load_image_rgb,
    preprocess_for_inference,
    preprocess_rgb_image,
)


def test_preprocess_rgb_image_shape_and_dtype():
    sample = np.full((320, 480, 3), 128, dtype=np.uint8)
    resized, tensor = preprocess_rgb_image(sample, size=IMAGE_SIZE)

    assert resized.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert resized.dtype == np.uint8
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == torch.float32


def test_preprocess_for_inference_from_file_and_denormalize(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    arr = np.random.default_rng(7).integers(20, 220, size=(300, 300, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    loaded = load_image_rgb(img_path)
    assert loaded.shape == (300, 300, 3)

    resized, batch_tensor = preprocess_for_inference(img_path, size=IMAGE_SIZE)
    assert batch_tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert resized.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)

    restored = denormalize_tensor(batch_tensor)
    assert restored.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert np.mean(np.abs(restored.astype(float) - resized.astype(float))) < 2.0


def test_load_image_rgb_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image_rgb(tmp_path / "does_not_exist.png")
