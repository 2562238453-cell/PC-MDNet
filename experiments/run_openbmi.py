"""Run the harmonized 33-channel experiment on OpenBMI's BIDS/EDF cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import experiment as h
import numpy as np

from common import DatasetArrays
from openbmi_folds import build_balanced_split

CACHE = Path(__file__).resolve().parent / "openbmi_33ch" / "cache"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "openbmi"


def load_c(ds: str, seed: int, direction: str):
    fold = int(ds[-1])
    metadata = np.load(CACHE / "metadata_stimulus_only.npz")
    data = DatasetArrays(
        raw=np.load(CACHE / "raw_stimulus_only_normalized.npy", mmap_mode="r"),
        epc=np.load(CACHE / "epc_corrected.npy", mmap_mode="r"),
        subject=metadata["subject"],
        day=metadata["day"],
        block=metadata["block"],
        stimulus=metadata["stimulus"],
        channel_names=metadata["channel_names"],
    )
    split = build_balanced_split(data, seed, direction.replace("to", "->"), fold)
    return metadata, {
        "background": split.background,
        "enrolled": split.enrolled,
        "train": split.train_idx,
        "val": split.val_idx,
        "target": split.known_idx,
        "y_train": split.y_train,
        "y_val": split.y_val,
        "y_target": split.y_known,
        "source": split.source_day,
        "target_session": split.target_day,
    }


def prepare_c(ds: str, s: dict, run: Path):
    raw = np.asarray(
        np.load(CACHE / "raw_stimulus_only_normalized.npy", mmap_mode="r"),
        dtype="float32",
    )
    raw = raw - raw.mean(axis=-1, keepdims=True)
    train_rms = float(np.sqrt(np.mean(raw[s["train"]].astype("float64") ** 2)))
    raw /= max(train_rms, 1e-8)
    epc = np.asarray(np.load(CACHE / "epc_corrected.npy", mmap_mode="r"))
    selected = {
        "mode": "trial_zscore",
        "source_probe_acc": None,
        "source_scalar_rms": train_rms,
    }
    (run / "preprocessing_selection.json").write_text(
        json.dumps(
            {
                "candidates": [selected],
                "selected": selected,
                "target_used": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return raw, epc, selected


def main() -> None:
    global CACHE, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--directions", nargs="+", default=["D1toD2", "D2toD1"])
    parser.add_argument("--stage", choices=["train"], default="train")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()

    CACHE = args.cache_dir.resolve()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    h.OUT = OUT
    h.CACHE = CACHE
    h.RUNNER_SCRIPT = Path(__file__)
    h.load = load_c
    h.prepare = prepare_c
    runs = [
        (f"C{fold}", seed, direction)
        for fold in args.folds
        for seed in args.seeds
        for direction in args.directions
    ]
    for ds, seed, direction in runs:
        h.fit_run(ds, seed, direction)


if __name__ == "__main__":
    main()
