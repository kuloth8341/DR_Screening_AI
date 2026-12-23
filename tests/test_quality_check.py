"""Tests for basic retinal image quality assessment."""

import cv2
import numpy as np

from backend.quality_check import assess_image_quality


def _make_sharp_fundus_like_image(size: int = 384) -> np.ndarray:
    img = np.full((size, size, 3), (18, 18, 22), dtype=np.uint8)
    center = (size // 2, size // 2)
    cv2.circle(img, center, size // 3, (195, 110, 75), -1)
    # Add vessel-like crisp lines for contrast and edge variance
    for angle in range(0, 360, 30):
        rad = np.deg2rad(angle)
        x2 = int(center[0] + np.cos(rad) * (size // 3))
        y2 = int(center[1] + np.sin(rad) * (size // 3))
        cv2.line(img, center, (x2, y2), (90, 35, 30), 2)
    cv2.circle(img, (center[0] - 40, center[1]), 22, (240, 215, 160), -1)
    return img


def test_quality_check_acceptable_image():
    sharp_img = _make_sharp_fundus_like_image(384)
    res = assess_image_quality(sharp_img)

    assert res.quality_status == "acceptable"
    assert res.recapture_recommended is False
    assert res.measurements["width"] == 384
    assert res.measurements["height"] == 384
    assert res.checks["dimensions"] == "pass"
    assert res.checks["brightness"] == "pass"
    assert res.checks["contrast"] == "pass"
    assert res.checks["blur"] == "pass"


def test_quality_check_rejects_dark_blurry_small_image():
    dark_small = np.full((128, 128, 3), 5, dtype=np.uint8)
    res = assess_image_quality(dark_small)

    assert res.quality_status == "unsuitable"
    assert res.recapture_recommended is True
    assert res.checks["dimensions"] == "fail"
    assert res.checks["brightness"] == "fail"
    assert res.checks["contrast"] == "fail"
    assert res.checks["blur"] == "fail"
