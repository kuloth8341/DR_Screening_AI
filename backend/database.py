"""SQLite database models and CRUD helpers for DR_Screening_AI."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "outputs" / "dr_screening.db"
DEFAULT_RETENTION_DAYS = int(os.environ.get("DR_RETENTION_DAYS", "90"))


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def get_database_url(db_url: Optional[str] = None) -> str:
    if db_url:
        return db_url
    env_url = os.environ.get("DR_DATABASE_URL")
    if env_url:
        return env_url
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


class Base(DeclarativeBase):
    pass


class Patient(Base):
    """Pseudonymous research participant record without PII."""

    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pseudonymous_id: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    region_code: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    screenings: Mapped[list["Screening"]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )


class Screening(Base):
    """Retinal image screening session record."""

    __tablename__ = "screenings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    screening_uid: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    patient_id: Mapped[int] = mapped_column(
        ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    model_version: Mapped[str] = mapped_column(
        String(128), default="untrained-unavailable", nullable=False
    )
    data_retention_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )

    patient: Mapped["Patient"] = relationship(back_populates="screenings")
    quality_assessment: Mapped[Optional["QualityAssessment"]] = relationship(
        back_populates="screening", uselist=False, cascade="all, delete-orphan"
    )
    result: Mapped[Optional["Result"]] = relationship(
        back_populates="screening", uselist=False, cascade="all, delete-orphan"
    )
    referral_record: Mapped[Optional["ReferralRecord"]] = relationship(
        back_populates="screening", uselist=False, cascade="all, delete-orphan"
    )


class QualityAssessment(Base):
    """Basic image quality check measurements and status."""

    __tablename__ = "quality_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    screening_id: Mapped[int] = mapped_column(
        ForeignKey("screenings.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    quality_status: Mapped[str] = mapped_column(String(32), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    brightness_mean: Mapped[float] = mapped_column(Float, nullable=False)
    contrast_std: Mapped[float] = mapped_column(Float, nullable=False)
    blur_laplacian_var: Mapped[float] = mapped_column(Float, nullable=False)
    recapture_recommended: Mapped[bool] = mapped_column(Boolean, nullable=False)
    recapture_reason: Mapped[str] = mapped_column(Text, nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False)
    assessed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    screening: Mapped["Screening"] = relationship(back_populates="quality_assessment")


class Result(Base):
    """AI screening inference output and optional explainability artifact paths."""

    __tablename__ = "results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    screening_id: Mapped[int] = mapped_column(
        ForeignKey("screenings.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    probabilities_json: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    gradcam_method: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    gradcam_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    side_by_side_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    cautious_summary: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    screening: Mapped["Screening"] = relationship(back_populates="result")


class ReferralRecord(Base):
    """Research workflow referral tracking record requiring clinician approval."""

    __tablename__ = "referral_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    screening_id: Mapped[int] = mapped_column(
        ForeignKey("screenings.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    referral_status: Mapped[str] = mapped_column(String(64), nullable=False)
    priority_tier: Mapped[str] = mapped_column(String(32), nullable=False)
    guidance_note: Mapped[str] = mapped_column(Text, nullable=False)
    clinician_approved: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    screening: Mapped["Screening"] = relationship(back_populates="referral_record")


def build_engine(db_url: Optional[str] = None):
    url = get_database_url(db_url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


_ENGINE = None
_SESSION_FACTORY = None


def init_db(db_url: Optional[str] = None):
    """Initialize database engine, session factory, and create tables."""
    global _ENGINE, _SESSION_FACTORY
    _ENGINE = build_engine(db_url)
    Base.metadata.create_all(bind=_ENGINE)
    _SESSION_FACTORY = sessionmaker(
        bind=_ENGINE, autocommit=False, autoflush=False, expire_on_commit=False
    )
    return _ENGINE


def get_session_factory():
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        init_db()
    return _SESSION_FACTORY


def get_db() -> Generator[Session, None, None]:
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()


def check_db_health(db: Session) -> bool:
    try:
        db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def generate_pseudonymous_id() -> str:
    return f"PT-{uuid.uuid4().hex[:10].upper()}"


def get_or_create_patient(
    db: Session,
    pseudonymous_id: Optional[str] = None,
    region_code: Optional[str] = None,
) -> Patient:
    pid = (pseudonymous_id or "").strip() or generate_pseudonymous_id()
    patient = db.query(Patient).filter(Patient.pseudonymous_id == pid).first()
    if patient is not None:
        return patient
    patient = Patient(
        pseudonymous_id=pid,
        region_code=region_code.strip() if region_code else None,
    )
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient


def create_screening_record(
    db: Session,
    patient: Patient,
    stored_filename: str,
    image_path: str,
    file_size_bytes: int,
    image_width: int,
    image_height: int,
    model_version: str = "untrained-unavailable",
    retention_days: Optional[int] = None,
) -> Screening:
    days = DEFAULT_RETENTION_DAYS if retention_days is None else retention_days
    expires_at = utcnow() + timedelta(days=days) if days > 0 else None
    screening = Screening(
        screening_uid=f"SCR-{uuid.uuid4().hex[:12].upper()}",
        patient_id=patient.id,
        stored_filename=stored_filename,
        image_path=image_path,
        file_size_bytes=file_size_bytes,
        image_width=image_width,
        image_height=image_height,
        model_version=model_version,
        data_retention_expires_at=expires_at,
    )
    db.add(screening)
    db.commit()
    db.refresh(screening)
    return screening


def upsert_quality_assessment(
    db: Session,
    screening: Screening,
    quality_status: str,
    width: int,
    height: int,
    brightness_mean: float,
    contrast_std: float,
    blur_laplacian_var: float,
    recapture_recommended: bool,
    recapture_reason: str,
    details: dict,
) -> QualityAssessment:
    qa = (
        db.query(QualityAssessment)
        .filter(QualityAssessment.screening_id == screening.id)
        .first()
    )
    details_json = json.dumps(details)
    if qa is None:
        qa = QualityAssessment(
            screening_id=screening.id,
            quality_status=quality_status,
            width=width,
            height=height,
            brightness_mean=brightness_mean,
            contrast_std=contrast_std,
            blur_laplacian_var=blur_laplacian_var,
            recapture_recommended=recapture_recommended,
            recapture_reason=recapture_reason,
            details_json=details_json,
        )
        db.add(qa)
    else:
        qa.quality_status = quality_status
        qa.width = width
        qa.height = height
        qa.brightness_mean = brightness_mean
        qa.contrast_std = contrast_std
        qa.blur_laplacian_var = blur_laplacian_var
        qa.recapture_recommended = recapture_recommended
        qa.recapture_reason = recapture_reason
        qa.details_json = details_json
        qa.assessed_at = utcnow()
    db.commit()
    db.refresh(qa)
    return qa


def upsert_result_and_referral(
    db: Session,
    screening: Screening,
    predicted_class: int,
    predicted_label: str,
    confidence: float,
    probabilities: dict,
    model_version: str,
    cautious_summary: str,
    referral_status: str,
    priority_tier: str,
    guidance_note: str,
) -> tuple[Result, ReferralRecord]:
    screening.model_version = model_version
    result = db.query(Result).filter(Result.screening_id == screening.id).first()
    probs_json = json.dumps(probabilities)
    if result is None:
        result = Result(
            screening_id=screening.id,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            confidence=confidence,
            probabilities_json=probs_json,
            model_version=model_version,
            cautious_summary=cautious_summary,
        )
        db.add(result)
    else:
        result.predicted_class = predicted_class
        result.predicted_label = predicted_label
        result.confidence = confidence
        result.probabilities_json = probs_json
        result.model_version = model_version
        result.cautious_summary = cautious_summary
        result.created_at = utcnow()

    referral = (
        db.query(ReferralRecord)
        .filter(ReferralRecord.screening_id == screening.id)
        .first()
    )
    if referral is None:
        referral = ReferralRecord(
            screening_id=screening.id,
            referral_status=referral_status,
            priority_tier=priority_tier,
            guidance_note=guidance_note,
            clinician_approved=False,
        )
        db.add(referral)
    else:
        referral.referral_status = referral_status
        referral.priority_tier = priority_tier
        referral.guidance_note = guidance_note
        referral.clinician_approved = False
        referral.updated_at = utcnow()

    db.commit()
    db.refresh(result)
    db.refresh(referral)
    return result, referral


def update_result_gradcam(
    db: Session,
    screening_id: int,
    method: str,
    gradcam_path: str,
    side_by_side_path: str,
) -> Optional[Result]:
    result = db.query(Result).filter(Result.screening_id == screening_id).first()
    if result is None:
        return None
    result.gradcam_method = method
    result.gradcam_path = gradcam_path
    result.side_by_side_path = side_by_side_path
    db.commit()
    db.refresh(result)
    return result


def _safe_unlink(file_path: Optional[str], allowed_roots: tuple[Path, ...]) -> None:
    if not file_path:
        return
    try:
        candidate = Path(file_path)
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        else:
            candidate = candidate.resolve()
        if any(
            root.resolve() == candidate or root.resolve() in candidate.parents
            for root in allowed_roots
        ):
            if candidate.is_file():
                candidate.unlink()
    except OSError:
        pass


def delete_screening_record(
    db: Session,
    screening_id: int,
    uploads_dir: Optional[Path] = None,
    outputs_dir: Optional[Path] = None,
) -> bool:
    screening = db.query(Screening).filter(Screening.id == screening_id).first()
    if screening is None:
        return False

    up_dir = uploads_dir or (PROJECT_ROOT / "uploads")
    out_dir = outputs_dir or (PROJECT_ROOT / "outputs")
    allowed = (up_dir, out_dir)

    _safe_unlink(screening.image_path, allowed)
    if screening.result is not None:
        _safe_unlink(screening.result.gradcam_path, allowed)
        _safe_unlink(screening.result.side_by_side_path, allowed)

    patient_id = screening.patient_id
    db.delete(screening)
    db.flush()

    remaining = (
        db.query(Screening).filter(Screening.patient_id == patient_id).count()
    )
    if remaining == 0:
        patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if patient is not None:
            db.delete(patient)

    db.commit()
    return True


def purge_expired_screenings(
    db: Session,
    uploads_dir: Optional[Path] = None,
    outputs_dir: Optional[Path] = None,
) -> int:
    now = utcnow()
    expired_ids = [
        row[0]
        for row in db.query(Screening.id)
        .filter(
            Screening.data_retention_expires_at.is_not(None),
            Screening.data_retention_expires_at < now,
        )
        .all()
    ]
    deleted_count = 0
    for sid in expired_ids:
        if delete_screening_record(db, sid, uploads_dir=uploads_dir, outputs_dir=outputs_dir):
            deleted_count += 1
    return deleted_count
