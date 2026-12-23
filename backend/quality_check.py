"""Basic retinal image quality assessment heuristics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Union

import cv2
import numpy as np

from backend.preprocessing import load_image_rgb


MIN_RECOMMENDED_DIM = 224
MIN_PASS_DIM = 256
MIN_BRIGHTNESS = 35.0
MAX_BRIGHTNESS = 220.0
BORDERLINE_LOW_BRIGHTNESS = 50.0
BORDERLINE_HIGH_BRIGHTNESS = 200.0
MIN_CONTRAST_STD = 18.0
BORDERLINE_CONTRAST_STD = 28.0
MIN_BLUR_LAPLACIAN_VAR = 40.0
BORDERLINE_BLUR_LAPLACIAN_VAR = 85.0
MAX_DARK_PIXEL_RATIO = 0.85
MAX_BRIGHT_PIXEL_RATIO = 0.35


@dataclass(frozen=True)
class QualityCheckResult:
    quality_status: str
    measurements: Dict[str, float | int]
    checks: Dict[str, str]
    recapture_recommended: bool
    recapture_recommendation: str


def assess_image_quality(
    source: Union[str, Path, bytes, np.ndarray],
) -> QualityCheckResult:
    """Run basic heuristic quality checks on a retinal image.

    Note: Basic pixel heuristics do not guarantee clinical image suitability.
    """
    rgb = load_image_rgb(source)
    height, width = rgb.shape[:2]
    aspect_ratio = round(width / max(height, 1), 4)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness_mean = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    blur_laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dark_pixel_ratio = float(np.mean(gray < 15))
    bright_pixel_ratio = float(np.mean(gray > 245))

    checks: Dict[str, str] = {}
    fail_reasons: list[str] = []
    warn_reasons: list[str] = []

    min_dim = min(width, height)
    if min_dim < MIN_RECOMMENDED_DIM:
        checks["dimensions"] = "fail"
        fail_reasons.append(
            f"Resolution {width}x{height} is below minimum {MIN_RECOMMENDED_DIM}px."
        )
    elif min_dim < MIN_PASS_DIM:
        checks["dimensions"] = "borderline"
        warn_reasons.append(
            f"Resolution {width}x{height} is marginal (<{MIN_PASS_DIM}px)."
        )
    else:
        checks["dimensions"] = "pass"

    if brightness_mean < MIN_BRIGHTNESS or dark_pixel_ratio > MAX_DARK_PIXEL_RATIO:
        checks["brightness"] = "fail"
        fail_reasons.append("Image appears severely underexposed / too dark.")
    elif brightness_mean > MAX_BRIGHTNESS or bright_pixel_ratio > MAX_BRIGHT_PIXEL_RATIO:
        checks["brightness"] = "fail"
        fail_reasons.append("Image appears overexposed / washed out.")
    elif (
        brightness_mean < BORDERLINE_LOW_BRIGHTNESS
        or brightness_mean > BORDERLINE_HIGH_BRIGHTNESS
    ):
        checks["brightness"] = "borderline"
        warn_reasons.append("Illumination is suboptimal (slightly dark or bright).")
    else:
        checks["brightness"] = "pass"

    if contrast_std < MIN_CONTRAST_STD:
        checks["contrast"] = "fail"
        fail_reasons.append("Contrast is too low to distinguish retinal structures.")
    elif contrast_std < BORDERLINE_CONTRAST_STD:
        checks["contrast"] = "borderline"
        warn_reasons.append("Contrast is moderately low.")
    else:
        checks["contrast"] = "pass"

    if blur_laplacian_var < MIN_BLUR_LAPLACIAN_VAR:
        checks["blur"] = "fail"
        fail_reasons.append("Image appears out of focus or motion-blurred.")
    elif blur_laplacian_var < BORDERLINE_BLUR_LAPLACIAN_VAR:
        checks["blur"] = "borderline"
        warn_reasons.append("Image sharpness is borderline.")
    else:
        checks["blur"] = "pass"

    if fail_reasons:
        quality_status = "unsuitable"
        recapture_recommended = True
        recapture_recommendation = (
            "Recapture recommended before screening research review: "
            + " ".join(fail_reasons)
            + " Ensure proper fundus illumination, clean optics, and steady focus."
        )
    elif warn_reasons:
        quality_status = "borderline"
        recapture_recommended = True
        recapture_recommendation = (
            "Image quality is borderline; consider recapturing if feasible: "
            + " ".join(warn_reasons)
        )
    else:
        quality_status = "acceptable"
        recapture_recommended = False
        recapture_recommendation = (
            "Basic automated quality heuristics passed. Note that basic quality "
            "checks do not guarantee clinical image suitability."
        )

    measurements: Dict[str, float | int] = {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": float(aspect_ratio),
        "brightness_mean": round(brightness_mean, 2),
        "contrast_std": round(contrast_std, 2),
        "blur_laplacian_var": round(blur_laplacian_var, 2),
        "dark_pixel_ratio": round(dark_pixel_ratio, 4),
        "bright_pixel_ratio": round(bright_pixel_ratio, 4),
    }

    return QualityCheckResult(
        quality_status=quality_status,
        measurements=measurements,
        checks=checks,
        recapture_recommended=recapture_recommended,
        recapture_recommendation=recapture_recommendation,
    )
