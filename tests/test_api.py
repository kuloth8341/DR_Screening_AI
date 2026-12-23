"""End-to-end FastAPI endpoint tests for DR_Screening_AI."""

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend import main as backend_main
from backend.database import init_db
from backend.prediction import ScreeningModelManager
from model.model_architecture import DiabeticRetinopathyClassifier, save_checkpoint


def _build_sharp_png_bytes(size: int = 320) -> bytes:
    img = np.full((size, size, 3), (18, 18, 22), dtype=np.uint8)
    center = (size // 2, size // 2)
    cv2.circle(img, center, size // 3, (195, 110, 75), -1)
    for angle in range(0, 360, 30):
        rad = np.deg2rad(angle)
        x2 = int(center[0] + np.cos(rad) * (size // 3))
        y2 = int(center[1] + np.sin(rad) * (size // 3))
        cv2.line(img, center, (x2, y2), (90, 35, 30), 2)
    cv2.circle(img, (center[0] - 35, center[1]), 20, (240, 215, 160), -1)
    buf = BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def _configure_isolated_app(monkeypatch, tmp_path: Path, with_checkpoint: bool):
    uploads_dir = tmp_path / "uploads"
    outputs_dir = tmp_path / "outputs"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    db_path = outputs_dir / "api_test.db"
    ckpt_path = outputs_dir / "ckpt.pth"

    monkeypatch.setenv("DR_UPLOADS_DIR", str(uploads_dir))
    monkeypatch.setenv("DR_OUTPUTS_DIR", str(outputs_dir))
    monkeypatch.setenv("DR_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("DR_MODEL_CHECKPOINT_PATH", str(ckpt_path))

    if with_checkpoint:
        model = DiabeticRetinopathyClassifier(num_classes=5, pretrained=False)
        save_checkpoint(
            model=model,
            checkpoint_path=ckpt_path,
            epoch=2,
            model_version="efficientnet_b0_api_test",
        )

    init_db(f"sqlite:///{db_path.as_posix()}")
    backend_main.model_manager = ScreeningModelManager(checkpoint_path=ckpt_path)
    app = backend_main.create_app()
    return TestClient(app), uploads_dir, outputs_dir


def test_api_blocks_prediction_without_trained_model(monkeypatch, tmp_path: Path):
    client, _, _ = _configure_isolated_app(monkeypatch, tmp_path, with_checkpoint=False)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False

    png_bytes = _build_sharp_png_bytes()
    up = client.post(
        "/api/upload",
        files={"file": ("fundus.png", png_bytes, "image/png")},
        data={"patient_pseudonymous_id": "PT-NO-CKPT"},
    )
    assert up.status_code == 201
    sid = up.json()["screening_id"]

    pred = client.post("/api/predict", json={"screening_id": sid})
    assert pred.status_code == 503
    assert "Model not trained yet" in pred.json()["detail"]

    exp = client.post("/api/explain", json={"screening_id": sid, "method": "gradcam++"})
    assert exp.status_code == 503
    assert "Model not trained yet" in exp.json()["detail"]


def test_api_rejects_invalid_uploads(monkeypatch, tmp_path: Path):
    client, _, _ = _configure_isolated_app(monkeypatch, tmp_path, with_checkpoint=False)

    bad_ext = client.post(
        "/api/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400

    bad_content = client.post(
        "/api/upload",
        files={"file": ("fake.png", b"not-an-image", "image/png")},
    )
    assert bad_content.status_code == 400


def test_api_full_screening_workflow_and_delete(monkeypatch, tmp_path: Path):
    client, _, _ = _configure_isolated_app(monkeypatch, tmp_path, with_checkpoint=True)

    root = client.get("/")
    assert root.status_code == 200

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    png_bytes = _build_sharp_png_bytes()
    up = client.post(
        "/api/upload",
        files={"file": ("../../evil_name.png", png_bytes, "image/png")},
        data={"patient_pseudonymous_id": "PT-RURAL-99", "region_code": "CAMP-01"},
    )
    assert up.status_code == 201
    up_data = up.json()
    assert "evil_name" not in up_data["stored_filename"]
    sid = up_data["screening_id"]

    qa = client.post("/api/quality-check", json={"screening_id": sid})
    assert qa.status_code == 200
    assert qa.json()["quality_status"] == "acceptable"

    pred = client.post("/api/predict", json={"screening_id": sid})
    assert pred.status_code == 200
    pred_data = pred.json()
    assert 0 <= pred_data["predicted_class"] <= 4
    assert len(pred_data["probabilities"]) == 5

    exp = client.post("/api/explain", json={"screening_id": sid, "method": "gradcam++"})
    assert exp.status_code == 200
    exp_data = exp.json()
    assert exp_data["method"] == "gradcam++"
    assert exp_data["heatmap_overlay_url"].startswith("/outputs/")
    assert exp_data["side_by_side_url"].startswith("/outputs/")

    hist = client.get("/api/history")
    assert hist.status_code == 200
    assert hist.json()["total"] == 1

    detail = client.get(f"/api/history/{sid}")
    assert detail.status_code == 200
    assert detail.json()["result"]["gradcam_method"] == "gradcam++"

    deleted = client.delete(f"/api/history/{sid}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    after = client.get(f"/api/history/{sid}")
    assert after.status_code == 404
