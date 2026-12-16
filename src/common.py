"""Data structures, split helpers, and metrics used by the experiment scripts."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE_DIR = ROOT / "experiments" / "openbmi_33ch" / "cache"
RESULTS_DIR = ROOT / "results"


@dataclass
class DatasetArrays:
    raw: np.ndarray
    epc: np.ndarray
    subject: np.ndarray
    day: np.ndarray
    block: np.ndarray
    stimulus: np.ndarray
    channel_names: np.ndarray


@dataclass
class ProtocolSplit:
    background: np.ndarray
    calibration: np.ndarray
    enrolled: np.ndarray
    unknown: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    known_idx: np.ndarray
    unknown_idx: np.ndarray
    label_encoder: LabelEncoder
    y_train: np.ndarray
    y_val: np.ndarray
    y_known: np.ndarray
    source_day: int
    target_day: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_corrected_dataset() -> DatasetArrays:
    metadata = np.load(CACHE_DIR / "metadata_stimulus_only.npz")
    return DatasetArrays(
        raw=np.load(CACHE_DIR / "raw_stimulus_only_normalized.npy", mmap_mode="r"),
        epc=np.load(CACHE_DIR / "epc_corrected.npy", mmap_mode="r"),
        subject=metadata["subject"],
        day=metadata["day"],
        block=metadata["block"],
        stimulus=metadata["stimulus"],
        channel_names=metadata["channel_names"],
    )


def split_roles(subjects: np.ndarray, seed: int):
    identities = np.unique(subjects)
    rng = np.random.default_rng(seed + 20260714)
    identities = rng.permutation(identities)
    return identities[:8], identities[8:10], identities[10:25], identities[25:30]


def build_primary_split(
    data: DatasetArrays, seed: int, direction: str
) -> ProtocolSplit:
    source_day, target_day = (1, 2) if direction == "D1->D2" else (2, 1)
    background, calibration, enrolled, unknown = split_roles(data.subject, seed)
    rng = np.random.default_rng(seed + 991)
    train, val = [], []
    for sid in enrolled:
        indices = np.flatnonzero((data.day == source_day) & (data.subject == sid))
        rng.shuffle(indices)
        n_val = max(1, int(round(0.2 * len(indices))))
        val.extend(indices[:n_val])
        train.extend(indices[n_val:])
    train_idx = np.sort(train)
    val_idx = np.sort(val)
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


def interpolated_eer(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    difference = fpr - fnr
    crossings = np.flatnonzero(difference[:-1] * difference[1:] <= 0)
    if len(crossings):
        i = int(crossings[0])
        weight = abs(difference[i + 1]) / (
            abs(difference[i]) + abs(difference[i + 1]) + 1e-12
        )
        return float(
            weight * (fpr[i] + fnr[i]) / 2
            + (1 - weight) * (fpr[i + 1] + fnr[i + 1]) / 2
        )
    i = int(np.argmin(np.abs(difference)))
    return float((fpr[i] + fnr[i]) / 2)


def macro_eer(probabilities: np.ndarray, y_true: np.ndarray) -> float:
    eers = []
    for class_index in range(probabilities.shape[1]):
        binary = (y_true == class_index).astype(int)
        if binary.min() == binary.max():
            continue
        eers.append(interpolated_eer(binary, probabilities[:, class_index]))
    return float(np.mean(eers))


def binary_known_unknown_eer(
    known_scores: np.ndarray, unknown_scores: np.ndarray
) -> float:
    labels = np.concatenate([np.ones(len(known_scores)), np.zeros(len(unknown_scores))])
    scores = np.concatenate([known_scores, unknown_scores])
    return interpolated_eer(labels, scores)


def classification_metrics(
    probabilities: np.ndarray, y_true: np.ndarray
) -> dict[str, float]:
    prediction = probabilities.argmax(axis=1)
    return {
        "target_acc": float(accuracy_score(y_true, prediction)),
        "weighted_f1": float(f1_score(y_true, prediction, average="weighted")),
        "weighted_precision": float(
            precision_score(y_true, prediction, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true, prediction, average="weighted", zero_division=0)
        ),
        "macro_eer": macro_eer(probabilities, y_true),
    }


def pooled_det(probabilities: np.ndarray, y_true: np.ndarray):
    one_hot = np.eye(probabilities.shape[1], dtype="int8")[y_true]
    fpr, tpr, thresholds = roc_curve(one_hot.ravel(), probabilities.ravel())
    return fpr, 1.0 - tpr, thresholds
