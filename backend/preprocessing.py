"""Consistent retinal image preprocessing for training and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps


IMAGE_SIZE: int = 224
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def load_image_rgb(source: Union[str, Path, bytes, np.ndarray]) -> np.ndarray:
    """Load an image from path, bytes, or ndarray into an RGB uint8 numpy array."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return arr.copy()
        raise ValueError(f"Unsupported image array shape: {arr.shape}")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    if isinstance(source, (bytes, bytearray)):
        arr = np.frombuffer(source, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image bytes into a valid image.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    raise TypeError(f"Unsupported image source type: {type(source).__name__}")


def resize_rgb_image(image_rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize an RGB image to (size, size) using deterministic interpolation."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {image_rgb.shape}")
    if size <= 0:
        raise ValueError("Target size must be a positive integer.")
    h, w = image_rgb.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    return cv2.resize(image_rgb, (size, size), interpolation=interp)


def normalize_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    """Convert an RGB uint8 image (H, W, 3) into normalized float32 tensor (3, H, W)."""
    float_img = image_rgb.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    normalized = (float_img - mean) / std
    chw = np.transpose(normalized, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw, dtype=np.float32))


def preprocess_rgb_image(
    image_rgb: np.ndarray, size: int = IMAGE_SIZE
) -> Tuple[np.ndarray, torch.Tensor]:
    """Resize RGB image and convert to normalized EfficientNet-B0 tensor (3, H, W)."""
    resized = resize_rgb_image(image_rgb, size=size)
    tensor = normalize_to_tensor(resized)
    return resized, tensor


def preprocess_for_inference(
    source: Union[str, Path, bytes, np.ndarray], size: int = IMAGE_SIZE
) -> Tuple[np.ndarray, torch.Tensor]:
    """Load, resize, and normalize image into (resized_rgb, batch_tensor_1x3xHxW)."""
    rgb = load_image_rgb(source)
    resized, tensor = preprocess_rgb_image(rgb, size=size)
    return resized, tensor.unsqueeze(0)


def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized (3, H, W) or (1, 3, H, W) tensor back to uint8 RGB."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    restored = np.clip((arr * std + mean) * 255.0, 0.0, 255.0)
    return restored.astype(np.uint8)
