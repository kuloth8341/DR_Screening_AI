"""Training pipeline for EfficientNet-B0 Diabetic Retinopathy research model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from backend.preprocessing import IMAGE_SIZE
from model.dataset_loader import (
    RetinalDRDataset,
    compute_balanced_class_weights,
    load_dataset_dataframe,
    split_dataset_patient_aware,
)
from model.evaluate import evaluate_model_on_loader, save_confusion_matrix_plot
from model.model_architecture import (
    DEFAULT_CHECKPOINT_PATH,
    DiabeticRetinopathyClassifier,
    NUM_CLASSES,
    get_device,
    save_checkpoint,
    set_seed,
)


def train_model(
    train_csv: str | Path,
    train_images_dir: str | Path,
    val_csv: Optional[str | Path] = None,
    val_images_dir: Optional[str | Path] = None,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    val_ratio: float = 0.2,
    seed: int = 42,
    pretrained: bool = True,
    model_version: str = "efficientnet_b0_dr_v1",
    num_workers: int = 0,
    output_dir: str | Path = "outputs/training",
) -> Dict[str, Any]:
    """Train EfficientNet-B0 with class weighting, validation, and checkpointing."""
    set_seed(seed)
    device = get_device()

    full_df, group_source = load_dataset_dataframe(train_csv, train_images_dir)
    if val_csv is not None and val_images_dir is not None:
        train_df = full_df
        val_df, val_group_source = load_dataset_dataframe(val_csv, val_images_dir)
    else:
        has_groups = group_source != "none_available"
        train_df, val_df = split_dataset_patient_aware(
            full_df, val_ratio=val_ratio, seed=seed, has_patient_groups=has_groups
        )
        val_group_source = group_source

    train_dataset = RetinalDRDataset(
        train_df, image_size=IMAGE_SIZE, augment=True, seed=seed
    )
    val_dataset = RetinalDRDataset(
        val_df, image_size=IMAGE_SIZE, augment=False, seed=seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    class_weights = compute_balanced_class_weights(
        train_df["label"].to_numpy(), num_classes=NUM_CLASSES
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = DiabeticRetinopathyClassifier(
        num_classes=NUM_CLASSES, pretrained=pretrained
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )

    best_score = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, Any] = {}
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_seen = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_n = inputs.size(0)
            running_loss += float(loss.item()) * batch_n
            total_seen += batch_n

        scheduler.step()
        train_loss = running_loss / max(total_seen, 1)
        val_metrics = evaluate_model_on_loader(model, val_loader, device)
        val_f1 = float(val_metrics["macro_f1_score"])

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_f1,
            "val_macro_roc_auc": val_metrics["macro_roc_auc"],
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_macro_f1={val_f1:.4f}"
        )

        if val_f1 >= best_score:
            best_score = val_f1
            best_epoch = epoch
            best_val_metrics = val_metrics
            save_checkpoint(
                model=model,
                checkpoint_path=checkpoint_path,
                epoch=epoch,
                model_version=model_version,
                val_metrics=val_metrics,
                seed=seed,
                extra_metadata={
                    "train_samples": len(train_df),
                    "val_samples": len(val_df),
                    "patient_group_source": group_source,
                    "val_group_source": val_group_source,
                    "pretrained_init": pretrained,
                },
            )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_version": model_version,
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "patient_group_source": group_source,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "history": history,
    }
    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if best_val_metrics:
        save_confusion_matrix_plot(
            best_val_metrics["confusion_matrix"],
            out_dir / "best_val_confusion_matrix.png",
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 on APTOS 2019 / EyePACS DR dataset."
    )
    parser.add_argument("--train-csv", required=True, help="Path to training CSV.")
    parser.add_argument(
        "--train-images-dir", required=True, help="Path to training images folder."
    )
    parser.add_argument("--val-csv", default=None, help="Optional validation CSV.")
    parser.add_argument(
        "--val-images-dir", default=None, help="Optional validation images folder."
    )
    parser.add_argument(
        "--checkpoint-path",
        default=str(DEFAULT_CHECKPOINT_PATH),
        help="Destination path for best trained checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--model-version", default="efficientnet_b0_dr_v1")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/training")
    args = parser.parse_args()

    train_model(
        train_csv=args.train_csv,
        train_images_dir=args.train_images_dir,
        val_csv=args.val_csv,
        val_images_dir=args.val_images_dir,
        checkpoint_path=args.checkpoint_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        val_ratio=args.val_ratio,
        seed=args.seed,
        pretrained=not args.no_pretrained,
        model_version=args.model_version,
        num_workers=args.num_workers,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
