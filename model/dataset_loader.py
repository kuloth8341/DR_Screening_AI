"""CSV-based retinal dataset loader supporting APTOS 2019 and EyePACS formats."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedShuffleSplit,
)
from torch.utils.data import Dataset

from backend.preprocessing import (
    IMAGE_SIZE,
    load_image_rgb,
    normalize_to_tensor,
    resize_rgb_image,
)


SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")
EYEPACS_PATIENT_PATTERN = re.compile(r"^(.+?)_(?:left|right)$", re.IGNORECASE)


def infer_columns(df: pd.DataFrame) -> Tuple[str, str, Optional[str]]:
    """Detect image ID, diagnosis label, and optional patient ID columns."""
    cols_lower = {c.lower(): c for c in df.columns}

    image_col = None
    for candidate in ("id_code", "image", "image_id", "filename", "file_name", "path"):
        if candidate in cols_lower:
            image_col = cols_lower[candidate]
            break
    if image_col is None:
        raise ValueError(
            "CSV must include an image identifier column such as "
            "'id_code' (APTOS 2019) or 'image' (EyePACS)."
        )

    label_col = None
    for candidate in ("diagnosis", "level", "label", "dr_grade", "target"):
        if candidate in cols_lower:
            label_col = cols_lower[candidate]
            break
    if label_col is None:
        raise ValueError(
            "CSV must include a DR label column such as "
            "'diagnosis' (APTOS 2019) or 'level' (EyePACS)."
        )

    patient_col = None
    for candidate in ("patient_id", "subject_id", "patient", "participant_id"):
        if candidate in cols_lower:
            patient_col = cols_lower[candidate]
            break

    return image_col, label_col, patient_col


def resolve_image_file(images_dir: Path, image_id: str) -> Path:
    """Resolve an image identifier (with or without extension) inside images_dir."""
    direct = images_dir / str(image_id)
    if direct.is_file():
        return direct
    stem = str(image_id)
    for ext in SUPPORTED_EXTENSIONS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find image file for identifier '{image_id}' in {images_dir}"
    )


def extract_patient_groups(
    df: pd.DataFrame, image_col: str, patient_col: Optional[str]
) -> Tuple[Optional[np.ndarray], str]:
    """Return patient-level group array when available to prevent train/val/test leakage."""
    if patient_col is not None:
        groups = df[patient_col].astype(str).to_numpy()
        return groups, f"column:{patient_col}"

    stems = df[image_col].astype(str).apply(lambda x: Path(x).stem)
    matched = [EYEPACS_PATIENT_PATTERN.match(s) for s in stems]
    if all(m is not None for m in matched) and len(matched) > 0:
        groups = np.array([m.group(1) for m in matched])  # type: ignore[union-attr]
        return groups, "eyepacs_filename_prefix"

    return None, "none_available"


def load_dataset_dataframe(
    csv_path: str | Path,
    images_dir: str | Path,
    verify_files: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """Load and normalize APTOS 2019 / EyePACS CSV metadata."""
    csv_file = Path(csv_path)
    img_root = Path(images_dir)
    if not csv_file.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_file}")
    if not img_root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {img_root}")

    raw_df = pd.read_csv(csv_file)
    if raw_df.empty:
        raise ValueError(f"Dataset CSV is empty: {csv_file}")

    image_col, label_col, patient_col = infer_columns(raw_df)
    groups, group_source = extract_patient_groups(raw_df, image_col, patient_col)

    records: List[Dict[str, object]] = []
    for idx, row in raw_df.iterrows():
        img_id = str(row[image_col]).strip()
        label = int(row[label_col])
        if label < 0 or label > 4:
            raise ValueError(f"Invalid DR label {label} at row {idx}; expected 0..4.")
        if verify_files:
            resolved_path = str(resolve_image_file(img_root, img_id))
        else:
            resolved_path = str(img_root / img_id)
        patient_group = str(groups[idx]) if groups is not None else img_id
        records.append(
            {
                "image_id": img_id,
                "image_path": resolved_path,
                "label": label,
                "patient_group": patient_group,
            }
        )

    return pd.DataFrame(records), group_source


def split_dataset_patient_aware(
    df: pd.DataFrame,
    val_ratio: float = 0.2,
    seed: int = 42,
    has_patient_groups: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train and validation keeping patient groups separated."""
    if len(df) < 2:
        raise ValueError("At least 2 samples are required to split dataset.")
    labels = df["label"].to_numpy()
    groups = df["patient_group"].to_numpy()

    unique_groups = np.unique(groups)
    if has_patient_groups and len(unique_groups) >= 2:
        n_splits = max(2, int(round(1.0 / max(min(val_ratio, 0.5), 0.1))))
        n_splits = min(n_splits, len(unique_groups))
        try:
            sgkf = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )
            train_idx, val_idx = next(sgkf.split(df, labels, groups))
            # Verify StratifiedGroupKFold did not violate group separation
            if set(groups[train_idx]).isdisjoint(set(groups[val_idx])):
                return (
                    df.iloc[train_idx].reset_index(drop=True),
                    df.iloc[val_idx].reset_index(drop=True),
                )
        except ValueError:
            pass

        gss = GroupShuffleSplit(
            n_splits=1, test_size=val_ratio, random_state=seed
        )
        train_idx, val_idx = next(gss.split(df, labels, groups))
        return (
            df.iloc[train_idx].reset_index(drop=True),
            df.iloc[val_idx].reset_index(drop=True),
        )

    try:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=val_ratio, random_state=seed
        )
        train_idx, val_idx = next(splitter.split(df, labels))
    except ValueError:
        rng = np.random.default_rng(seed)
        indices = np.arange(len(df))
        rng.shuffle(indices)
        val_count = max(1, int(round(len(df) * val_ratio)))
        val_idx = indices[:val_count]
        train_idx = indices[val_count:]

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
    )


def apply_fundus_augmentation(
    image_rgb: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Apply conservative retinal-preserving augmentations on resized RGB uint8 image."""
    img = image_rgb.copy()
    if rng.random() < 0.5:
        img = np.fliplr(img).copy()
    if rng.random() < 0.5:
        img = np.flipud(img).copy()
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        img = np.rot90(img, k=k).copy()
    if rng.random() < 0.4:
        alpha = float(rng.uniform(0.9, 1.1))
        beta = float(rng.uniform(-10.0, 10.0))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
            np.uint8
        )
    return img


class RetinalDRDataset(Dataset):
    """PyTorch Dataset sharing exact inference preprocessing."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_size: int = IMAGE_SIZE,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.image_size = image_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[index]
        rgb = load_image_rgb(str(row["image_path"]))
        resized = resize_rgb_image(rgb, size=self.image_size)
        if self.augment:
            resized = apply_fundus_augmentation(resized, self.rng)
        tensor = normalize_to_tensor(resized)
        return tensor, int(row["label"])


def compute_balanced_class_weights(
    labels: np.ndarray, num_classes: int = 5
) -> torch.Tensor:
    """Compute inverse-frequency class weights handling missing classes safely."""
    counts = np.bincount(labels.astype(int), minlength=num_classes).astype(np.float32)
    total = float(counts.sum())
    weights = np.ones(num_classes, dtype=np.float32)
    present = counts > 0
    num_present = int(present.sum())
    if num_present > 0 and total > 0:
        weights[present] = total / (num_present * counts[present])
        weights[present] = weights[present] / weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)
