"""FastAPI application for Explainable AI Diabetic Retinopathy Screening."""

from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy.orm import Session

from backend.database import (
    DEFAULT_RETENTION_DAYS,
    PROJECT_ROOT,
    Patient,
    Screening,
    check_db_health,
    create_screening_record,
    delete_screening_record,
    get_db,
    get_or_create_patient,
    init_db,
    purge_expired_screenings,
    update_result_gradcam,
    upsert_quality_assessment,
    upsert_result_and_referral,
)
from backend.gradcam import generate_gradcam_explanation
from backend.prediction import ModelNotTrainedError, ScreeningModelManager
from backend.preprocessing import IMAGE_SIZE
from backend.quality_check import assess_image_quality
from backend.schemas import (
    CLINICAL_DISCLAIMER,
    DR_CLASS_LABELS,
    DeleteScreeningResponse,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    QualityCheckRequest,
    QualityCheckResponse,
    QualityMeasurements,
    ReferralGuidance,
    ScreeningDetailResponse,
    ScreeningHistoryItem,
    ScreeningHistoryListResponse,
    UploadResponse,
)
from backend.database import utcnow


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MIN_UPLOAD_DIM = 64
MAX_UPLOAD_DIM = 8192
MAX_UPLOAD_BYTES = int(os.environ.get("DR_MAX_UPLOAD_MB", "10")) * 1024 * 1024


def get_uploads_dir() -> Path:
    path = Path(os.environ.get("DR_UPLOADS_DIR", str(PROJECT_ROOT / "uploads")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_outputs_dir() -> Path:
    path = Path(os.environ.get("DR_OUTPUTS_DIR", str(PROJECT_ROOT / "outputs")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_frontend_dir() -> Path:
    return PROJECT_ROOT / "frontend"


def _relative_url_for(file_path: Optional[str], base_dir: Path, mount_prefix: str) -> Optional[str]:
    if not file_path:
        return None
    p = Path(file_path)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    else:
        p = p.resolve()
    try:
        rel = p.relative_to(base_dir.resolve())
        return f"{mount_prefix}/{rel.as_posix()}"
    except ValueError:
        return f"{mount_prefix}/{p.name}"


def _resolve_stored_path(stored_path: str) -> Path:
    p = Path(stored_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


model_manager = ScreeningModelManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_uploads_dir()
    out_dir = get_outputs_dir()
    (out_dir / "gradcam").mkdir(parents=True, exist_ok=True)
    init_db()
    model_manager.reload()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Explainable AI for Diabetic Retinopathy Screening in Rural India",
        description=(
            "Research prototype supporting retinal image screening analysis "
            "with EfficientNet-B0 and Grad-CAM/Grad-CAM++. Not for clinical diagnosis."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    uploads_dir = get_uploads_dir()
    outputs_dir = get_outputs_dir()
    frontend_dir = get_frontend_dir()

    if frontend_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")
    app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")
    app.mount("/outputs", StaticFiles(directory=str(outputs_dir)), name="outputs")

    @app.get("/", include_in_schema=False)
    async def serve_dashboard():
        index_file = get_frontend_dir() / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        return JSONResponse(
            {
                "name": "Explainable AI for Diabetic Retinopathy Screening in Rural India",
                "status": "running",
                "disclaimer": CLINICAL_DISCLAIMER,
            }
        )

    @app.get("/health", response_model=HealthResponse)
    def health_check(db: Session = Depends(get_db)):
        db_ok = check_db_health(db)
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            device=str(model_manager.device),
            cuda_available=bool(torch.cuda.is_available()),
            model_loaded=model_manager.is_loaded,
            model_version=model_manager.model_version,
            model_status_message=model_manager.status_message,
            database_connected=db_ok,
            retention_days=DEFAULT_RETENTION_DAYS,
            timestamp=utcnow(),
        )

    @app.get("/api/model-info", response_model=ModelInfoResponse)
    def get_model_info():
        return ModelInfoResponse(**model_manager.get_model_info())

    @app.post(
        "/api/upload",
        response_model=UploadResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_retinal_image(
        file: UploadFile = File(...),
        patient_pseudonymous_id: Optional[str] = Form(default=None),
        region_code: Optional[str] = Form(default=None),
        db: Session = Depends(get_db),
    ):
        original_name = Path(file.filename or "").name
        ext = Path(original_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid file type. Only JPG, JPEG, and PNG images are accepted.",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )

        # Validate image integrity and dimensions via Pillow
        from io import BytesIO

        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img_format = (img.format or "").upper()
                if img_format not in ALLOWED_PIL_FORMATS:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="File contents do not match a valid JPG or PNG image.",
                    )
                img = ImageOps.exif_transpose(img)
                width, height = img.size
                img.verify()
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Corrupted or unreadable image file.",
            )

        if (
            width < MIN_UPLOAD_DIM
            or height < MIN_UPLOAD_DIM
            or width > MAX_UPLOAD_DIM
            or height > MAX_UPLOAD_DIM
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Image dimensions {width}x{height} out of allowed bounds "
                    f"({MIN_UPLOAD_DIM}px to {MAX_UPLOAD_DIM}px)."
                ),
            )

        safe_ext = ".jpg" if img_format == "JPEG" else ".png"
        safe_filename = f"retinal_{uuid.uuid4().hex}{safe_ext}"
        dest_dir = get_uploads_dir()
        dest_path = (dest_dir / safe_filename).resolve()
        if dest_dir.resolve() not in dest_path.parents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid storage destination.",
            )

        dest_path.write_bytes(raw_bytes)

        patient = get_or_create_patient(
            db,
            pseudonymous_id=patient_pseudonymous_id,
            region_code=region_code,
        )
        try:
            rel_path = dest_path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel_path = str(dest_path)

        screening = create_screening_record(
            db=db,
            patient=patient,
            stored_filename=safe_filename,
            image_path=rel_path,
            file_size_bytes=len(raw_bytes),
            image_width=width,
            image_height=height,
            model_version=model_manager.model_version,
        )

        return UploadResponse(
            screening_id=screening.id,
            screening_uid=screening.screening_uid,
            patient_pseudonymous_id=patient.pseudonymous_id,
            stored_filename=safe_filename,
            image_url=f"/uploads/{safe_filename}",
            file_size_bytes=len(raw_bytes),
            width=width,
            height=height,
            created_at=screening.created_at,
        )

    @app.post("/api/quality-check", response_model=QualityCheckResponse)
    def run_quality_check(
        payload: QualityCheckRequest,
        db: Session = Depends(get_db),
    ):
        screening = (
            db.query(Screening).filter(Screening.id == payload.screening_id).first()
        )
        if screening is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening {payload.screening_id} not found.",
            )

        img_path = _resolve_stored_path(screening.image_path)
        if not img_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Stored retinal image file not found on disk.",
            )

        qa_res = assess_image_quality(img_path)
        qa_row = upsert_quality_assessment(
            db=db,
            screening=screening,
            quality_status=qa_res.quality_status,
            width=int(qa_res.measurements["width"]),
            height=int(qa_res.measurements["height"]),
            brightness_mean=float(qa_res.measurements["brightness_mean"]),
            contrast_std=float(qa_res.measurements["contrast_std"]),
            blur_laplacian_var=float(qa_res.measurements["blur_laplacian_var"]),
            recapture_recommended=qa_res.recapture_recommended,
            recapture_reason=qa_res.recapture_recommendation,
            details={"checks": qa_res.checks, "measurements": qa_res.measurements},
        )

        return QualityCheckResponse(
            screening_id=screening.id,
            quality_status=qa_row.quality_status,
            measurements=QualityMeasurements(**qa_res.measurements),
            checks=qa_res.checks,
            recapture_recommended=qa_row.recapture_recommended,
            recapture_recommendation=qa_row.recapture_reason,
            assessed_at=qa_row.assessed_at,
        )

    @app.post("/api/predict", response_model=PredictResponse)
    def predict_screening(
        payload: PredictRequest,
        db: Session = Depends(get_db),
    ):
        screening = (
            db.query(Screening).filter(Screening.id == payload.screening_id).first()
        )
        if screening is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening {payload.screening_id} not found.",
            )

        img_path = _resolve_stored_path(screening.image_path)
        if not img_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Stored retinal image file not found on disk.",
            )

        qa_row = screening.quality_assessment
        if qa_row is None:
            qa_res = assess_image_quality(img_path)
            qa_row = upsert_quality_assessment(
                db=db,
                screening=screening,
                quality_status=qa_res.quality_status,
                width=int(qa_res.measurements["width"]),
                height=int(qa_res.measurements["height"]),
                brightness_mean=float(qa_res.measurements["brightness_mean"]),
                contrast_std=float(qa_res.measurements["contrast_std"]),
                blur_laplacian_var=float(qa_res.measurements["blur_laplacian_var"]),
                recapture_recommended=qa_res.recapture_recommended,
                recapture_reason=qa_res.recapture_recommendation,
                details={"checks": qa_res.checks, "measurements": qa_res.measurements},
            )

        if qa_row.quality_status == "unsuitable" and not payload.allow_poor_quality:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Image quality check marked this upload as 'unsuitable'. "
                    f"{qa_row.recapture_reason}"
                ),
            )

        try:
            outcome = model_manager.predict_image(
                img_path, quality_status=qa_row.quality_status
            )
        except ModelNotTrainedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            )

        result_row, referral_row = upsert_result_and_referral(
            db=db,
            screening=screening,
            predicted_class=outcome.predicted_class,
            predicted_label=outcome.predicted_label,
            confidence=outcome.confidence,
            probabilities=outcome.probabilities_map,
            model_version=outcome.model_version,
            cautious_summary=outcome.cautious_summary,
            referral_status=outcome.referral_status,
            priority_tier=outcome.priority_tier,
            guidance_note=outcome.guidance_note,
        )

        patient = db.query(Patient).filter(Patient.id == screening.patient_id).first()
        return PredictResponse(
            screening_id=screening.id,
            screening_uid=screening.screening_uid,
            patient_pseudonymous_id=patient.pseudonymous_id if patient else "UNKNOWN",
            predicted_class=result_row.predicted_class,
            predicted_label=result_row.predicted_label,
            confidence=result_row.confidence,
            probabilities=outcome.probabilities,
            quality_status=qa_row.quality_status,
            model_version=result_row.model_version,
            cautious_summary=result_row.cautious_summary,
            referral_guidance=ReferralGuidance(
                referral_status=referral_row.referral_status,
                priority_tier=referral_row.priority_tier,
                guidance_note=referral_row.guidance_note,
                clinician_approved=referral_row.clinician_approved,
            ),
            created_at=result_row.created_at,
        )

    @app.post("/api/explain", response_model=ExplainResponse)
    def explain_screening(
        payload: ExplainRequest,
        db: Session = Depends(get_db),
    ):
        screening = (
            db.query(Screening).filter(Screening.id == payload.screening_id).first()
        )
        if screening is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening {payload.screening_id} not found.",
            )

        img_path = _resolve_stored_path(screening.image_path)
        if not img_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Stored retinal image file not found on disk.",
            )

        try:
            model, meta = model_manager.require_model()
        except ModelNotTrainedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            )

        target_cls = payload.target_class
        if target_cls is None and screening.result is not None:
            target_cls = screening.result.predicted_class

        outputs_dir = get_outputs_dir()
        gradcam_dir = outputs_dir / "gradcam"
        artifacts = generate_gradcam_explanation(
            model=model,
            target_layer=model.target_gradcam_layer,
            image_path=img_path,
            output_dir=gradcam_dir,
            file_stem=screening.screening_uid.lower(),
            device=model_manager.device,
            method=payload.method,
            target_class=target_cls,
            input_size=int(meta.get("input_size", IMAGE_SIZE)),
        )

        try:
            rel_overlay = artifacts.overlay_path.resolve().relative_to(PROJECT_ROOT).as_posix()
            rel_side = artifacts.side_by_side_path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel_overlay = str(artifacts.overlay_path)
            rel_side = str(artifacts.side_by_side_path)

        update_result_gradcam(
            db=db,
            screening_id=screening.id,
            method=artifacts.method,
            gradcam_path=rel_overlay,
            side_by_side_path=rel_side,
        )

        uploads_dir = get_uploads_dir()
        return ExplainResponse(
            screening_id=screening.id,
            method=artifacts.method,
            target_class=artifacts.target_class,
            target_label=artifacts.target_label,
            original_image_url=_relative_url_for(
                screening.image_path, uploads_dir, "/uploads"
            )
            or f"/uploads/{screening.stored_filename}",
            heatmap_overlay_url=_relative_url_for(
                str(artifacts.overlay_path), outputs_dir, "/outputs"
            )
            or "",
            side_by_side_url=_relative_url_for(
                str(artifacts.side_by_side_path), outputs_dir, "/outputs"
            )
            or "",
            generated_at=utcnow(),
        )

    @app.get("/api/history", response_model=ScreeningHistoryListResponse)
    def list_screening_history(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        db: Session = Depends(get_db),
    ):
        purge_expired_screenings(
            db, uploads_dir=get_uploads_dir(), outputs_dir=get_outputs_dir()
        )
        total = db.query(Screening).count()
        rows = (
            db.query(Screening)
            .order_by(Screening.created_at.desc(), Screening.id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        uploads_dir = get_uploads_dir()
        outputs_dir = get_outputs_dir()
        items = []
        for s in rows:
            qa = s.quality_assessment
            res = s.result
            ref = s.referral_record
            items.append(
                ScreeningHistoryItem(
                    screening_id=s.id,
                    screening_uid=s.screening_uid,
                    patient_pseudonymous_id=s.patient.pseudonymous_id
                    if s.patient
                    else "UNKNOWN",
                    stored_filename=s.stored_filename,
                    image_url=_relative_url_for(s.image_path, uploads_dir, "/uploads")
                    or f"/uploads/{s.stored_filename}",
                    width=s.image_width,
                    height=s.image_height,
                    model_version=s.model_version,
                    quality_status=qa.quality_status if qa else None,
                    predicted_class=res.predicted_class if res else None,
                    predicted_label=res.predicted_label if res else None,
                    confidence=res.confidence if res else None,
                    referral_status=ref.referral_status if ref else None,
                    priority_tier=ref.priority_tier if ref else None,
                    heatmap_overlay_url=_relative_url_for(
                        res.gradcam_path, outputs_dir, "/outputs"
                    )
                    if res
                    else None,
                    side_by_side_url=_relative_url_for(
                        res.side_by_side_path, outputs_dir, "/outputs"
                    )
                    if res
                    else None,
                    created_at=s.created_at,
                )
            )
        return ScreeningHistoryListResponse(total=total, items=items)

    @app.get("/api/history/{screening_id}", response_model=ScreeningDetailResponse)
    def get_screening_detail(
        screening_id: int,
        db: Session = Depends(get_db),
    ):
        s = db.query(Screening).filter(Screening.id == screening_id).first()
        if s is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening {screening_id} not found.",
            )
        uploads_dir = get_uploads_dir()
        outputs_dir = get_outputs_dir()
        qa = s.quality_assessment
        res = s.result
        ref = s.referral_record

        qa_dict = None
        if qa is not None:
            qa_dict = {
                "quality_status": qa.quality_status,
                "width": qa.width,
                "height": qa.height,
                "brightness_mean": qa.brightness_mean,
                "contrast_std": qa.contrast_std,
                "blur_laplacian_var": qa.blur_laplacian_var,
                "recapture_recommended": qa.recapture_recommended,
                "recapture_reason": qa.recapture_reason,
                "details": json.loads(qa.details_json),
                "assessed_at": qa.assessed_at.isoformat(),
            }

        res_dict = None
        if res is not None:
            res_dict = {
                "predicted_class": res.predicted_class,
                "predicted_label": res.predicted_label,
                "confidence": res.confidence,
                "probabilities": json.loads(res.probabilities_json),
                "model_version": res.model_version,
                "gradcam_method": res.gradcam_method,
                "heatmap_overlay_url": _relative_url_for(
                    res.gradcam_path, outputs_dir, "/outputs"
                ),
                "side_by_side_url": _relative_url_for(
                    res.side_by_side_path, outputs_dir, "/outputs"
                ),
                "cautious_summary": res.cautious_summary,
                "created_at": res.created_at.isoformat(),
            }

        ref_dict = None
        if ref is not None:
            ref_dict = {
                "referral_status": ref.referral_status,
                "priority_tier": ref.priority_tier,
                "guidance_note": ref.guidance_note,
                "clinician_approved": ref.clinician_approved,
                "updated_at": ref.updated_at.isoformat(),
            }

        return ScreeningDetailResponse(
            screening_id=s.id,
            screening_uid=s.screening_uid,
            patient_pseudonymous_id=s.patient.pseudonymous_id
            if s.patient
            else "UNKNOWN",
            region_code=s.patient.region_code if s.patient else None,
            stored_filename=s.stored_filename,
            image_url=_relative_url_for(s.image_path, uploads_dir, "/uploads")
            or f"/uploads/{s.stored_filename}",
            file_size_bytes=s.file_size_bytes,
            width=s.image_width,
            height=s.image_height,
            model_version=s.model_version,
            created_at=s.created_at,
            quality_assessment=qa_dict,
            result=res_dict,
            referral_record=ref_dict,
        )

    @app.delete("/api/history/{screening_id}", response_model=DeleteScreeningResponse)
    def delete_screening(
        screening_id: int,
        db: Session = Depends(get_db),
    ):
        deleted = delete_screening_record(
            db,
            screening_id=screening_id,
            uploads_dir=get_uploads_dir(),
            outputs_dir=get_outputs_dir(),
        )
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening {screening_id} not found.",
            )
        return DeleteScreeningResponse(
            deleted=True,
            screening_id=screening_id,
            message=f"Screening {screening_id} and associated artifacts deleted.",
        )

    return app


app = create_app()
