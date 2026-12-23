"""Tests for EfficientNet-B0 checkpointing, dataset loader, evaluation, and prediction."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from backend.prediction import ModelNotTrainedError, ScreeningModelManager
from model.dataset_loader import load_dataset_dataframe, split_dataset_patient_aware
from model.evaluate import compute_multiclass_metrics
from model.model_architecture import (
    DiabeticRetinopathyClassifier,
    load_trained_model,
    save_checkpoint,
)
from model.train import train_model


def test_untrained_model_refuses_silent_inference(tmp_path: Path):
    missing_ckpt = tmp_path / "missing.pth"
    with pytest.raises(FileNotFoundError):
        load_trained_model(missing_ckpt)

    manager = ScreeningModelManager(checkpoint_path=missing_ckpt)
    assert manager.is_loaded is False
    assert "Model not trained yet" in manager.status_message

    sample_img = tmp_path / "eye.png"
    Image.new("RGB", (256, 256), color=(100, 80, 70)).save(sample_img)
    with pytest.raises(ModelNotTrainedError, match="Model not trained yet"):
        manager.predict_image(sample_img)


def test_checkpoint_save_load_and_prediction(tmp_path: Path):
    ckpt_path = tmp_path / "trained.pth"
    model = DiabeticRetinopathyClassifier(num_classes=5, pretrained=False)
    save_checkpoint(
        model=model,
        checkpoint_path=ckpt_path,
        epoch=3,
        model_version="efficientnet_b0_unit_test",
        val_metrics={"accuracy": 0.5},
        seed=42,
    )

    manager = ScreeningModelManager(checkpoint_path=ckpt_path)
    assert manager.is_loaded is True
    assert manager.model_version == "efficientnet_b0_unit_test"

    sample_img = tmp_path / "eye.png"
    Image.new("RGB", (256, 256), color=(120, 70, 50)).save(sample_img)
    outcome = manager.predict_image(sample_img, quality_status="acceptable")

    assert 0 <= outcome.predicted_class <= 4
    assert 0.0 <= outcome.confidence <= 1.0
    assert len(outcome.probabilities) == 5
    assert abs(sum(p["probability"] for p in outcome.probabilities) - 1.0) < 1e-3
    assert "not a clinical diagnosis" in outcome.cautious_summary.lower()
    assert "qualified healthcare professional" in outcome.guidance_note.lower()


def test_patient_level_split_and_tiny_training_run(tmp_path: Path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rows = []
    rng = np.random.default_rng(123)
    # EyePACS-style left/right pairs for 5 patients across labels 0..4
    for pid in range(1, 6):
        label = pid - 1
        for side in ("left", "right"):
            img_id = f"{pid}_{side}"
            arr = rng.integers(30, 210, size=(240, 240, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_dir / f"{img_id}.png")
            rows.append({"image": img_id, "level": label})

    csv_path = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    df, group_source = load_dataset_dataframe(csv_path, img_dir)
    assert group_source == "eyepacs_filename_prefix"
    train_df, val_df = split_dataset_patient_aware(
        df, val_ratio=0.2, seed=42, has_patient_groups=True
    )
    assert set(train_df["patient_group"]).isdisjoint(set(val_df["patient_group"]))

    ckpt_path = tmp_path / "mini_trained.pth"
    summary = train_model(
        train_csv=csv_path,
        train_images_dir=img_dir,
        checkpoint_path=ckpt_path,
        epochs=1,
        batch_size=4,
        pretrained=False,
        seed=42,
        output_dir=tmp_path / "train_out",
    )
    assert ckpt_path.is_file()
    assert summary["epochs"] == 1
    assert summary["best_epoch"] == 1


def test_multiclass_evaluation_metrics():
    y_true = np.array([0, 1, 2, 3, 4, 0, 2])
    y_prob = np.array(
        [
            [0.8, 0.05, 0.05, 0.05, 0.05],
            [0.1, 0.7, 0.1, 0.05, 0.05],
            [0.05, 0.1, 0.75, 0.05, 0.05],
            [0.05, 0.05, 0.1, 0.7, 0.1],
            [0.05, 0.05, 0.05, 0.15, 0.7],
            [0.85, 0.05, 0.04, 0.03, 0.03],
            [0.1, 0.1, 0.65, 0.1, 0.05],
        ]
    )
    metrics = compute_multiclass_metrics(y_true, y_prob)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_sensitivity_recall"] == 1.0
    assert metrics["macro_specificity"] == 1.0
    assert metrics["macro_f1_score"] == 1.0
    assert metrics["macro_roc_auc"] == 1.0
    assert metrics["macro_pr_auc"] == 1.0
    assert len(metrics["confusion_matrix"]) == 5
