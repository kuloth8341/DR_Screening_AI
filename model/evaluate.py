"""Multiclass evaluation metrics and confusion matrix utilities for DR screening."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from backend.preprocessing import IMAGE_SIZE
from backend.schemas import DR_CLASS_LABELS
from model.dataset_loader import RetinalDRDataset, load_dataset_dataframe
from model.model_architecture import NUM_CLASSES, get_device, load_trained_model


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> Dict[str, Any]:
    """Compute multiclass DR evaluation metrics without fabricating missing classes."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = np.argmax(y_prob, axis=1)

    labels_list = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels_list)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_cls, recall_cls, f1_cls, support_cls = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_list,
        zero_division=0,
    )

    specificity_cls: List[float] = []
    total_samples = int(cm.sum())
    for c in labels_list:
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        tn = total_samples - tp - fp - fn
        denom = tn + fp
        specificity_cls.append(float(tn / denom) if denom > 0 else 0.0)

    y_bin = label_binarize(y_true, classes=labels_list)
    if y_bin.shape[1] == 1:
        y_bin = np.hstack([1 - y_bin, y_bin])

    roc_auc_cls: List[Optional[float]] = []
    pr_auc_cls: List[Optional[float]] = []
    for c in labels_list:
        pos_count = int((y_true == c).sum())
        neg_count = int((y_true != c).sum())
        if pos_count > 0 and neg_count > 0:
            roc_auc_cls.append(float(roc_auc_score(y_bin[:, c], y_prob[:, c])))
            pr_auc_cls.append(float(average_precision_score(y_bin[:, c], y_prob[:, c])))
        else:
            roc_auc_cls.append(None)
            pr_auc_cls.append(None)

    valid_roc = [v for v in roc_auc_cls if v is not None]
    valid_pr = [v for v in pr_auc_cls if v is not None]

    macro_roc_auc = float(np.mean(valid_roc)) if valid_roc else None
    macro_pr_auc = float(np.mean(valid_pr)) if valid_pr else None

    per_class_metrics: Dict[str, Dict[str, Any]] = {}
    for c in labels_list:
        per_class_metrics[DR_CLASS_LABELS[c]] = {
            "class_id": c,
            "support": int(support_cls[c]),
            "precision": round(float(precision_cls[c]), 4),
            "recall_sensitivity": round(float(recall_cls[c]), 4),
            "specificity": round(float(specificity_cls[c]), 4),
            "f1_score": round(float(f1_cls[c]), 4),
            "roc_auc": round(roc_auc_cls[c], 4) if roc_auc_cls[c] is not None else None,
            "pr_auc": round(pr_auc_cls[c], 4) if pr_auc_cls[c] is not None else None,
        }

    present_mask = support_cls > 0
    macro_precision = (
        float(np.mean(precision_cls[present_mask])) if present_mask.any() else 0.0
    )
    macro_sensitivity = (
        float(np.mean(recall_cls[present_mask])) if present_mask.any() else 0.0
    )
    macro_f1 = float(np.mean(f1_cls[present_mask])) if present_mask.any() else 0.0
    macro_specificity = float(np.mean(specificity_cls))

    return {
        "num_samples": int(len(y_true)),
        "accuracy": round(accuracy, 4),
        "macro_sensitivity_recall": round(macro_sensitivity, 4),
        "macro_specificity": round(macro_specificity, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_f1_score": round(macro_f1, 4),
        "macro_roc_auc": round(macro_roc_auc, 4) if macro_roc_auc is not None else None,
        "macro_pr_auc": round(macro_pr_auc, 4) if macro_pr_auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class_metrics,
    }


def save_confusion_matrix_plot(
    cm: List[List[int]], output_path: str | Path
) -> Path:
    """Render and save a clean confusion matrix PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=int)
    labels = [DR_CLASS_LABELS[i] for i in range(len(arr))]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True DR Category",
        xlabel="Predicted DR Category",
        title="Diabetic Retinopathy Research Evaluation - Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = arr.max() / 2.0 if arr.size > 0 else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                format(arr[i, j], "d"),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


@torch.no_grad()
def evaluate_model_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """Run inference over a PyTorch DataLoader and return computed metrics."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.numpy())

    if not all_targets:
        raise ValueError("Evaluation DataLoader produced 0 batches.")

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    return compute_multiclass_metrics(y_true, y_prob, num_classes=NUM_CLASSES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained EfficientNet-B0 DR screening checkpoint."
    )
    parser.add_argument("--csv", required=True, help="Path to test/validation CSV.")
    parser.add_argument("--images-dir", required=True, help="Directory of test images.")
    parser.add_argument("--checkpoint", default=None, help="Path to trained .pth file.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--output-dir",
        default="outputs/evaluation",
        help="Directory to write metrics JSON and confusion matrix PNG.",
    )
    args = parser.parse_args()

    device = get_device()
    model, metadata = load_trained_model(args.checkpoint, device=device)
    df, group_source = load_dataset_dataframe(args.csv, args.images_dir)
    dataset = RetinalDRDataset(df, image_size=IMAGE_SIZE, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    metrics = evaluate_model_on_loader(model, loader, device)
    metrics["model_metadata"] = metadata
    metrics["patient_group_source"] = group_source
    metrics["device"] = str(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = out_dir / "evaluation_metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    cm_file = save_confusion_matrix_plot(
        metrics["confusion_matrix"], out_dir / "confusion_matrix.png"
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {metrics_file} and confusion matrix to {cm_file}")


if __name__ == "__main__":
    main()
