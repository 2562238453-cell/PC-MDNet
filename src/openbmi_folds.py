"""Balanced complementary-fold protocol for the 54-subject OpenBMI dataset."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import LabelEncoder

from common import DatasetArrays, ProtocolSplit

PARTITION_SEED = 20260822


def balanced_roles(subjects: np.ndarray, fold: int):
    identities = np.unique(subjects)
    if len(identities) != 54:
        raise ValueError(
            f"OpenBMI balanced confirmation requires 54 subjects, found {len(identities)}"
        )
    if fold not in (0, 1):
        raise ValueError(f"Fold must be 0 or 1, found {fold}")
    permutation = np.random.default_rng(PARTITION_SEED).permutation(identities)
    enrolled = permutation[:27] if fold == 0 else permutation[27:]
    complement = permutation[27:] if fold == 0 else permutation[:27]
    return complement[:14], complement[14:18], enrolled, complement[18:27]


def build_balanced_split(
    data: DatasetArrays, seed: int, direction: str, fold: int
) -> ProtocolSplit:
    if direction not in {"D1->D2", "D2->D1"}:
        raise ValueError(f"Unknown direction {direction!r}")
    source_day, target_day = (1, 2) if direction == "D1->D2" else (2, 1)
    background, calibration, enrolled, unknown = balanced_roles(data.subject, fold)
    rng = np.random.default_rng(seed + 991)
    train, validation = [], []
    for subject in enrolled:
        indices = np.flatnonzero((data.day == source_day) & (data.subject == subject))
        rng.shuffle(indices)
        n_validation = max(1, int(round(0.2 * len(indices))))
        validation.extend(indices[:n_validation])
        train.extend(indices[n_validation:])
    train_idx = np.sort(train)
    val_idx = np.sort(validation)
    known_idx = np.flatnonzero(
        (data.day == target_day) & np.isin(data.subject, enrolled)
    )
    unknown_idx = np.flatnonzero(
        (data.day == target_day) & np.isin(data.subject, unknown)
    )
    label_encoder = LabelEncoder().fit(data.subject[train_idx])
    return ProtocolSplit(
        background=background,
        calibration=calibration,
        enrolled=enrolled,
        unknown=unknown,
        train_idx=train_idx,
        val_idx=val_idx,
        known_idx=known_idx,
        unknown_idx=unknown_idx,
        label_encoder=label_encoder,
        y_train=label_encoder.transform(data.subject[train_idx]),
        y_val=label_encoder.transform(data.subject[val_idx]),
        y_known=label_encoder.transform(data.subject[known_idx]),
        source_day=source_day,
        target_day=target_day,
    )
