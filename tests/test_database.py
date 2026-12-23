"""Tests for SQLite database schema, CRUD operations, and deletion."""

from pathlib import Path

from backend.database import (
    Patient,
    QualityAssessment,
    ReferralRecord,
    Result,
    Screening,
    check_db_health,
    create_screening_record,
    delete_screening_record,
    get_or_create_patient,
    init_db,
    update_result_gradcam,
    upsert_quality_assessment,
    upsert_result_and_referral,
)


def test_database_tables_and_crud_lifecycle(tmp_path: Path):
    db_file = tmp_path / "test_dr.db"
    uploads_dir = tmp_path / "uploads"
    outputs_dir = tmp_path / "outputs"
    uploads_dir.mkdir()
    outputs_dir.mkdir()

    dummy_img = uploads_dir / "retinal_sample.png"
    dummy_img.write_bytes(b"fake-png-bytes")
    dummy_cam = outputs_dir / "cam_overlay.png"
    dummy_cam.write_bytes(b"fake-cam-bytes")

    engine = init_db(f"sqlite:///{db_file.as_posix()}")
    from sqlalchemy.orm import Session

    with Session(engine) as db:
        assert check_db_health(db) is True

        patient = get_or_create_patient(db, pseudonymous_id="PT-TEST01", region_code="CAMP-1")
        assert patient.pseudonymous_id == "PT-TEST01"

        screening = create_screening_record(
            db=db,
            patient=patient,
            stored_filename="retinal_sample.png",
            image_path=str(dummy_img),
            file_size_bytes=14,
            image_width=320,
            image_height=320,
            model_version="v-test",
        )
        assert screening.id > 0

        qa = upsert_quality_assessment(
            db=db,
            screening=screening,
            quality_status="acceptable",
            width=320,
            height=320,
            brightness_mean=110.0,
            contrast_std=45.0,
            blur_laplacian_var=120.0,
            recapture_recommended=False,
            recapture_reason="OK",
            details={"dimensions": "pass"},
        )
        assert qa.screening_id == screening.id

        res, ref = upsert_result_and_referral(
            db=db,
            screening=screening,
            predicted_class=2,
            predicted_label="Moderate DR",
            confidence=0.81,
            probabilities={"No DR": 0.1, "Moderate DR": 0.81},
            model_version="v-test",
            cautious_summary="Research summary.",
            referral_status="flagged_for_clinician_review",
            priority_tier="priority",
            guidance_note="Requires clinician approval.",
        )
        assert res.predicted_class == 2
        assert ref.clinician_approved is False

        updated = update_result_gradcam(
            db=db,
            screening_id=screening.id,
            method="gradcam++",
            gradcam_path=str(dummy_cam),
            side_by_side_path=str(dummy_cam),
        )
        assert updated is not None
        assert updated.gradcam_method == "gradcam++"

        deleted = delete_screening_record(
            db, screening.id, uploads_dir=uploads_dir, outputs_dir=outputs_dir
        )
        assert deleted is True
        assert not dummy_img.exists()
        assert not dummy_cam.exists()
        assert db.query(Screening).count() == 0
        assert db.query(QualityAssessment).count() == 0
        assert db.query(Result).count() == 0
        assert db.query(ReferralRecord).count() == 0
        assert db.query(Patient).count() == 0
