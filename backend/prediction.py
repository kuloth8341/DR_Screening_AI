"""Inference service and cautious research referral guidance for DR_Screening_AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from backend.preprocessing import IMAGE_SIZE, preprocess_for_inference
from backend.schemas import DR_CLASS_LABELS, MODEL_NOT_TRAINED_MESSAGE
from model.model_architecture import (
    ARCHITECTURE_NAME,
    DiabeticRetinopathyClassifier,
    NUM_CLASSES,
    get_device,
    load_trained_model,
    resolve_checkpoint_path,
)


class ModelNotTrainedError(RuntimeError):
    """Raised when inference or Grad-CAM is requested without a trained checkpoint."""


@dataclass(frozen=True)
class PredictionOutcome:
    predicted_class: int
    predicted_label: str
    confidence: float
    probabilities: List[Dict[str, Any]]
    probabilities_map: Dict[str, float]
    model_version: str
    cautious_summary: str
    referral_status: str
    priority_tier: str
    guidance_note: str


def build_cautious_guidance(
    predicted_class: int,
    predicted_label: str,
    confidence: float,
    quality_status: Optional[str] = None,
) -> Tuple[str, str, str, str]:
    """Return cautious summary, referral_status, priority_tier, and guidance_note.

    Never prescribes treatment; explicitly frames referral guidance as a research
    workflow requiring approval by qualified healthcare professionals.
    """
    conf_pct = round(confidence * 100.0, 1)
    quality_caveat = ""
    if quality_status in {"unsuitable", "borderline"}:
        quality_caveat = (
            f" Note: Basic image quality assessment was '{quality_status}', "
            "which may reduce reliability."
        )

    cautious_summary = (
        f"Research screening model output aligns with '{predicted_label}' "
        f"(category {predicted_class}) at {conf_pct}% model probability. "
        "This automated research score is not a clinical diagnosis."
        + quality_caveat
    )

    if predicted_class >= 3:
        referral_status = "flagged_for_priority_clinician_review"
        priority_tier = "urgent_review"
        guidance_note = (
            "Research workflow flag: Higher-grade DR features were scored by the "
            "screening prototype. Referral to an ophthalmologist is suggested as "
            "a research workflow step pending review and approval by a qualified "
            "healthcare professional."
        )
    elif predicted_class in {1, 2}:
        referral_status = "flagged_for_clinician_review"
        priority_tier = "priority"
        guidance_note = (
            "Research workflow flag: Mild-to-moderate DR indicators were scored by "
            "the screening prototype. Specialist review or follow-up scheduling "
            "requires evaluation and approval by a qualified healthcare professional."
        )
    else:
        referral_status = "pending_clinician_signoff"
        priority_tier = "routine"
        guidance_note = (
            "Research workflow note: Model probability was highest for 'No DR'. "
            "Routine screening follow-up and final interpretation remain subject "
            "to approval by qualified healthcare professionals."
        )

    return cautious_summary, referral_status, priority_tier, guidance_note


class ScreeningModelManager:
    """Manages trained model loading, device selection, and inference."""

    def __init__(self, checkpoint_path: Optional[str | Path] = None) -> None:
        self._checkpoint_override = checkpoint_path
        self.device: torch.device = get_device()
        self.model: Optional[DiabeticRetinopathyClassifier] = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.load_error: Optional[str] = None
        self.reload()

    @property
    def checkpoint_path(self) -> Path:
        return resolve_checkpoint_path(self._checkpoint_override)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.metadata is not None

    @property
    def model_version(self) -> str:
        if self.metadata and "model_version" in self.metadata:
            return str(self.metadata["model_version"])
        return "untrained-unavailable"

    @property
    def status_message(self) -> str:
        if self.is_loaded:
            return f"Loaded trained checkpoint ({self.model_version}) on {self.device}."
        return MODEL_NOT_TRAINED_MESSAGE

    def reload(self, checkpoint_path: Optional[str | Path] = None) -> bool:
        if checkpoint_path is not None:
            self._checkpoint_override = checkpoint_path
        self.device = get_device()
        try:
            model, meta = load_trained_model(
                checkpoint_path=self.checkpoint_path, device=self.device
            )
            self.model = model
            self.metadata = meta
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.metadata = None
            self.load_error = str(exc)
            return False

    def require_model(self) -> Tuple[DiabeticRetinopathyClassifier, Dict[str, Any]]:
        if not self.is_loaded or self.model is None or self.metadata is None:
            # Attempt a fresh check in case a checkpoint was trained after startup
            if self.reload() and self.model is not None and self.metadata is not None:
                return self.model, self.metadata
            raise ModelNotTrainedError(MODEL_NOT_TRAINED_MESSAGE)
        return self.model, self.metadata

    @torch.no_grad()
    def predict_image(
        self,
        image_path: str | Path,
        quality_status: Optional[str] = None,
    ) -> PredictionOutcome:
        model, meta = self.require_model()
        input_size = int(meta.get("input_size", IMAGE_SIZE))
        _, batch_tensor = preprocess_for_inference(image_path, size=input_size)
        batch_tensor = batch_tensor.to(self.device)

        model.eval()
        logits = model(batch_tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()

        predicted_class = int(max(range(len(probs)), key=lambda idx: probs[idx]))
        predicted_label = DR_CLASS_LABELS.get(predicted_class, f"Class {predicted_class}")
        confidence = float(probs[predicted_class])

        prob_list: List[Dict[str, Any]] = []
        prob_map: Dict[str, float] = {}
        for idx in range(NUM_CLASSES):
            label = DR_CLASS_LABELS[idx]
            val = round(float(probs[idx]), 6)
            prob_list.append(
                {"class_id": idx, "label": label, "probability": val}
            )
            prob_map[label] = val

        summary, ref_status, tier, guidance = build_cautious_guidance(
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            confidence=confidence,
            quality_status=quality_status,
        )

        return PredictionOutcome(
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            confidence=round(confidence, 6),
            probabilities=prob_list,
            probabilities_map=prob_map,
            model_version=str(meta.get("model_version", "efficientnet_b0_trained")),
            cautious_summary=summary,
            referral_status=ref_status,
            priority_tier=tier,
            guidance_note=guidance,
        )

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "architecture": ARCHITECTURE_NAME,
            "num_classes": NUM_CLASSES,
            "class_labels": DR_CLASS_LABELS,
            "input_size": IMAGE_SIZE,
            "model_loaded": self.is_loaded,
            "model_version": self.model_version,
            "checkpoint_path": str(self.checkpoint_path),
            "device": str(self.device),
            "cuda_available": bool(torch.cuda.is_available()),
            "status_message": self.status_message,
            "checkpoint_metadata": self.metadata,
        }
