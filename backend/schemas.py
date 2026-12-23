"""Pydantic schemas and configuration constants for DR_Screening_AI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


DR_CLASS_LABELS: Dict[int, str] = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

MODEL_NOT_TRAINED_MESSAGE = (
    "Model not trained yet. Please train or load a valid checkpoint."
)

CLINICAL_DISCLAIMER = (
    "Research Prototype Notice: This system supports retinal image screening "
    "research only. It does not provide a medical diagnosis, prescribe treatment, "
    "or replace an ophthalmologist or qualified healthcare professional."
)

QUALITY_DISCLAIMER = (
    "Basic automated quality checks assess image dimensions, brightness, "
    "contrast, and focus heuristics only. They do not guarantee clinical "
    "image suitability or diagnostic adequacy."
)

GRADCAM_DISCLAIMER = (
    "Explainability Notice: Grad-CAM/Grad-CAM++ heatmaps visualize regions "
    "receiving high model attention for the selected class. They are not "
    "clinical proof, anatomical segmentation, or causal medical evidence."
)


class HealthResponse(BaseModel):
    status: str
    device: str
    cuda_available: bool
    model_loaded: bool
    model_version: str
    model_status_message: str
    database_connected: bool
    retention_days: int
    timestamp: datetime


class UploadResponse(BaseModel):
    screening_id: int
    screening_uid: str
    patient_pseudonymous_id: str
    stored_filename: str
    image_url: str
    file_size_bytes: int
    width: int
    height: int
    created_at: datetime
    disclaimer: str = CLINICAL_DISCLAIMER


class QualityCheckRequest(BaseModel):
    screening_id: int = Field(..., gt=0)


class QualityMeasurements(BaseModel):
    width: int
    height: int
    aspect_ratio: float
    brightness_mean: float
    contrast_std: float
    blur_laplacian_var: float
    dark_pixel_ratio: float
    bright_pixel_ratio: float


class QualityCheckResponse(BaseModel):
    screening_id: int
    quality_status: str
    measurements: QualityMeasurements
    checks: Dict[str, str]
    recapture_recommended: bool
    recapture_recommendation: str
    disclaimer: str = QUALITY_DISCLAIMER
    assessed_at: datetime


class PredictRequest(BaseModel):
    screening_id: int = Field(..., gt=0)
    allow_poor_quality: bool = False


class ClassProbability(BaseModel):
    class_id: int
    label: str
    probability: float


class ReferralGuidance(BaseModel):
    referral_status: str
    priority_tier: str
    guidance_note: str
    clinician_approved: bool


class PredictResponse(BaseModel):
    screening_id: int
    screening_uid: str
    patient_pseudonymous_id: str
    predicted_class: int
    predicted_label: str
    confidence: float
    probabilities: List[ClassProbability]
    quality_status: Optional[str] = None
    model_version: str
    cautious_summary: str
    referral_guidance: ReferralGuidance
    disclaimer: str = CLINICAL_DISCLAIMER
    created_at: datetime


class ExplainRequest(BaseModel):
    screening_id: int = Field(..., gt=0)
    method: str = Field(default="gradcam++")
    target_class: Optional[int] = Field(default=None, ge=0, le=4)

    @field_validator("method")
    @classmethod
    def validate_method(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"gradcam", "gradcam++"}:
            raise ValueError("method must be 'gradcam' or 'gradcam++'")
        return normalized


class ExplainResponse(BaseModel):
    screening_id: int
    method: str
    target_class: int
    target_label: str
    original_image_url: str
    heatmap_overlay_url: str
    side_by_side_url: str
    disclaimer: str = GRADCAM_DISCLAIMER
    generated_at: datetime


class ScreeningHistoryItem(BaseModel):
    screening_id: int
    screening_uid: str
    patient_pseudonymous_id: str
    stored_filename: str
    image_url: str
    width: int
    height: int
    model_version: str
    quality_status: Optional[str] = None
    predicted_class: Optional[int] = None
    predicted_label: Optional[str] = None
    confidence: Optional[float] = None
    referral_status: Optional[str] = None
    priority_tier: Optional[str] = None
    heatmap_overlay_url: Optional[str] = None
    side_by_side_url: Optional[str] = None
    created_at: datetime


class ScreeningHistoryListResponse(BaseModel):
    total: int
    items: List[ScreeningHistoryItem]


class ScreeningDetailResponse(BaseModel):
    screening_id: int
    screening_uid: str
    patient_pseudonymous_id: str
    region_code: Optional[str] = None
    stored_filename: str
    image_url: str
    file_size_bytes: int
    width: int
    height: int
    model_version: str
    created_at: datetime
    quality_assessment: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    referral_record: Optional[Dict[str, Any]] = None
    disclaimer: str = CLINICAL_DISCLAIMER


class DeleteScreeningResponse(BaseModel):
    deleted: bool
    screening_id: int
    message: str


class ModelInfoResponse(BaseModel):
    architecture: str
    num_classes: int
    class_labels: Dict[int, str]
    input_size: int
    model_loaded: bool
    model_version: str
    checkpoint_path: str
    device: str
    cuda_available: bool
    status_message: str
    checkpoint_metadata: Optional[Dict[str, Any]] = None
