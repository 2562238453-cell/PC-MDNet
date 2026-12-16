"""Train the manuscript's source-selected PC-MDNet fusion stage."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import shutil
from pathlib import Path

import experiment as h
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "final_model"
SOURCE_CHOI = ROOT / "outputs" / "harmonized_33ch"
SOURCE_OPENBMI = ROOT / "outputs" / "openbmi"
CHOI_CACHE = ROOT / "work" / "harmonized_33ch" / "cache"
OPENBMI_CACHE = ROOT / "experiments" / "openbmi_33ch" / "cache"
P_LP_CANDIDATES = (0.0, 0.25, 0.5)
CONTRASTIVE_CANDIDATES = (0.0, 0.1)
ALPHA_CANDIDATES = (0.5, 1.0, 1.5)
FEATURE_DIM = 5536


class BalancedFusion(h.arch.BranchDropFusion):
    def __init__(
        self,
        n_classes: int,
        p_lp: float,
        p_st: float = 0.5,
        input_dim: int = FEATURE_DIM,
    ):
        super().__init__(input_dim, n_classes, p_st=p_st, p_lp=p_lp)


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def get_data_loader(dataset: str, cache_dir: Path):
    if dataset == "A":
        h.CACHE = cache_dir
        return h.load
    import run_openbmi

    run_openbmi.CACHE = cache_dir
    return run_openbmi.load_c


def make_drift(z, meta, split, seed):
    background = np.random.default_rng(4401 + seed).permutation(split["background"])
    stimuli, codes = np.unique(meta["stimulus"], return_inverse=True)
    blocks = np.unique(meta["block"][meta["day"] == split["source"]])
    dictionaries = []
    subjects = meta["subject"]
    days, block_ids, stimulus_ids = meta["day"], meta["block"], meta["stimulus"]
    for ids in (background[:-2], background[-2:]):
        per_stimulus = []
        for stimulus in stimuli:
            differences = []
            for subject in ids:
                means = []
                for block in blocks:
                    selected = (
                        (subjects == subject)
                        & (days == split["source"])
                        & (block_ids == block)
                        & (stimulus_ids == stimulus)
                    )
                    if not selected.any():
                        raise ValueError(
                            f"No source trials for auxiliary identity {subject}, "
                            f"block {block}, stimulus {stimulus}"
                        )
                    means.append(z[selected].mean(0))
                for first, second in itertools.combinations(range(len(blocks)), 2):
                    delta = means[second] - means[first]
                    differences.extend((delta, -delta))
            per_stimulus.append(differences)
        dictionaries.append(np.asarray(per_stimulus, dtype="float32"))
    raw, validation = dictionaries
    _, _, vectors = np.linalg.svd(raw.reshape(-1, z.shape[1]), full_matrices=False)
    basis = vectors[:32].astype("float32")
    dictionary = (raw @ basis.T) @ basis
    return {
        "dictionary": dictionary,
        "validation_dictionary": validation,
        "basis": basis,
        "stimulus_codes": codes,
        "fit_background": background[:-2],
        "validation_background": background[-2:],
    }


def validation_tensors(z, split, drift, seed):
    x = h.tensor(z[split["val"]])
    y = h.tensor(split["y_val"], torch.long)
    rng = np.random.default_rng(seed + 800)
    picks = rng.integers(drift["validation_dictionary"].shape[1], size=len(x))
    delta = h.tensor(
        drift["validation_dictionary"][drift["stimulus_codes"][split["val"]], picks]
    )
    delta = F.normalize(delta, dim=1) * (0.50 * x.norm(dim=1, keepdim=True))
    return x, y, delta


def source_score(model, x, y, delta):
    model.eval()
    with torch.no_grad():
        return float(
            0.5 * (F.cross_entropy(model(x), y) + F.cross_entropy(model(x + delta), y))
        )


def supervised_contrastive(a, b, labels, temperature=0.1):
    embeddings = F.normalize(torch.cat((a, b)), dim=1)
    labels = torch.cat((labels, labels))
    similarity = embeddings @ embeddings.T / temperature
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    log_denominator = torch.logsumexp(
        similarity.masked_fill(diagonal, -torch.inf), dim=1, keepdim=True
    )
    positives = (labels[:, None] == labels[None, :]) & ~diagonal
    return (
        -((similarity - log_denominator) * positives)
        .sum(1)
        .div(positives.sum(1).clamp_min(1))
        .mean()
    )


def attack(
    model, x, y, stimulus_codes, dictionary, basis, radius, candidates, generator
):
    cap = radius * x.norm(dim=1, keepdim=True)
    with torch.no_grad():
        indices = torch.randint(
            dictionary.shape[1],
            (len(x), candidates),
            device=x.device,
            generator=generator,
        )
        directions = (
            F.normalize(dictionary[stimulus_codes[:, None], indices], dim=2)
            * cap[:, None, :]
        )
        logits = model((x[:, None] + directions).flatten(0, 1))
        losses = F.cross_entropy(
            logits, y[:, None].expand(-1, candidates).flatten(), reduction="none"
        )
        losses = losses.reshape(len(x), candidates)
        delta = directions[torch.arange(len(x), device=x.device), losses.argmax(1)]
    for _ in range(3):
        delta = delta.detach().requires_grad_(True)
        gradient = torch.autograd.grad(F.cross_entropy(model(x + delta), y), delta)[0]
        gradient = (gradient @ basis.T) @ basis
        delta = delta.detach() + 0.25 * cap * F.normalize(gradient, dim=1)
        scale = torch.minimum(
            torch.ones_like(cap), cap / delta.norm(dim=1, keepdim=True).clamp_min(1e-8)
        )
        delta = delta * scale
    return delta.detach()


def fine_tune(base, z, split, drift, run, name, seed, contrastive_weight):
    record, checkpoint = run / f"{name}_source.json", run / f"{name}.pt"
    if record.exists() and checkpoint.exists():
        return json.loads(record.read_text(encoding="utf-8"))
    h.seed_everything(seed)
    model = copy.deepcopy(base).to(h.DEVICE)
    model.drop_enabled = False
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    x, y = h.tensor(z[split["train"]]), h.tensor(split["y_train"], torch.long)
    codes = h.tensor(drift["stimulus_codes"][split["train"]], torch.long)
    xv, yv, delta_v = validation_tensors(z, split, drift, seed)
    dictionary, basis = h.tensor(drift["dictionary"]), h.tensor(drift["basis"])
    permutation = torch.Generator(device=h.DEVICE).manual_seed(seed + 100)
    perturbation = torch.Generator(device=h.DEVICE).manual_seed(seed + 200)
    best_score, history = float("inf"), []
    base_state = h.state(base)
    for epoch in range(25):
        if epoch:
            order = torch.randperm(len(x), device=h.DEVICE, generator=permutation)
            for start in range(0, len(x), 128):
                indices = order[start : start + 128]
                xb, yb = x[indices], y[indices]
                model.eval()
                delta = attack(
                    model,
                    xb,
                    yb,
                    codes[indices],
                    dictionary,
                    basis,
                    0.5,
                    8,
                    perturbation,
                )
                model.train()
                embedding_a, embedding_b = model.encoder(xb), model.encoder(xb + delta)
                logits_a, logits_b = (
                    model.classifier(embedding_a),
                    model.classifier(embedding_b),
                )
                pa, pb = logits_a.softmax(1), logits_b.softmax(1)
                midpoint = 0.5 * (pa + pb)
                js = 0.5 * (
                    F.kl_div(midpoint.clamp_min(1e-8).log(), pa, reduction="batchmean")
                    + F.kl_div(
                        midpoint.clamp_min(1e-8).log(), pb, reduction="batchmean"
                    )
                )
                loss = (
                    F.cross_entropy(logits_a, yb)
                    + 0.75 * F.cross_entropy(logits_b, yb)
                    + 0.05 * js
                )
                if contrastive_weight:
                    loss = loss + contrastive_weight * supervised_contrastive(
                        embedding_a, embedding_b, yb
                    )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
        score = source_score(model, xv, yv, delta_v)
        history.append({"epoch": epoch, "source_nll": score})
        if score < best_score:
            best_score, best_state, best_epoch = score, h.state(model), epoch
    alpha_scores = []
    for alpha in ALPHA_CANDIDATES:
        candidate = {
            key: base_state[key] + alpha * (best_state[key] - base_state[key])
            for key in best_state
        }
        model.load_state_dict(candidate)
        score = source_score(model, xv, yv, delta_v)
        alpha_scores.append((score, alpha, candidate))
    score, alpha, selected_state = min(
        alpha_scores, key=lambda item: (item[0], abs(item[1] - 1.0))
    )
    torch.save(selected_state, checkpoint)
    result = {
        "name": name,
        "contrastive_weight": contrastive_weight,
        "best_epoch": best_epoch,
        "selected_alpha": alpha,
        "source_nll": score,
        "history": history,
        "alpha_candidates": [{"alpha": a, "source_nll": s} for s, a, _ in alpha_scores],
    }
    dump(record, result)
    return result


def train_one(dataset, seed, direction, source_root, output_root, load):
    previous = source_root / dataset / f"seed{seed}_{direction}"
    run = output_root / dataset / previous.name
    run.mkdir(parents=True, exist_ok=True)
    required = (previous / "features.npz", previous / "source_features_locked.json")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Run the corresponding source-training entry first: " + ", ".join(missing)
        )
    meta, split = load(dataset, seed, direction)
    z = np.load(previous / "features.npz", mmap_mode="r")["z"]
    if z.ndim != 2 or z.shape[1] != FEATURE_DIM or not np.isfinite(z).all():
        raise ValueError(
            f"Expected finite {FEATURE_DIM}-dimensional source features, got {z.shape}"
        )
    drift = make_drift(z, meta, split, seed)
    np.savez_compressed(
        run / "drift.npz",
        dictionary=drift["dictionary"],
        validation_dictionary=drift["validation_dictionary"],
        basis=drift["basis"],
        stimulus_codes=drift["stimulus_codes"],
        fit_background=drift["fit_background"],
        validation_background=drift["validation_background"],
    )
    model_seed = 20261002 + seed * 100 + split["source"]
    fusion_seed = model_seed + 3
    train_seed = model_seed + 4
    xv, yv, delta = validation_tensors(z, split, drift, train_seed)
    fusion_candidates = []
    for probability in P_LP_CANDIDATES:
        name = f"Fusion_LP{probability}"
        h.seed_everything(fusion_seed)
        model = BalancedFusion(
            len(split["enrolled"]), probability, input_dim=z.shape[1]
        ).to(h.DEVICE)
        model, _ = h.fit_classifier(
            model,
            z,
            split,
            fusion_seed,
            run,
            name,
            epochs=180,
            batch=128,
        )
        fusion_candidates.append(
            {
                "p_lp": probability,
                "name": name,
                "source_nll": source_score(model, xv, yv, delta),
            }
        )
    selected_fusion = min(
        fusion_candidates, key=lambda row: (row["source_nll"], row["p_lp"])
    )
    base = BalancedFusion(
        len(split["enrolled"]), selected_fusion["p_lp"], input_dim=z.shape[1]
    ).to(h.DEVICE)
    base.load_state_dict(
        torch.load(
            run / f"{selected_fusion['name']}.pt", map_location="cpu", weights_only=True
        )
    )
    base.drop_enabled = False
    contrastive = [
        fine_tune(
            base,
            z,
            split,
            drift,
            run,
            f"MD_ContrastiveWeight{weight}",
            train_seed,
            weight,
        )
        for weight in CONTRASTIVE_CANDIDATES
    ]
    selected = min(
        contrastive, key=lambda row: (row["source_nll"], row["contrastive_weight"])
    )
    shutil.copy2(run / f"{selected['name']}.pt", run / "PC_MDNet.pt")
    dump(
        run / "source_lock.json",
        {
            "dataset": dataset,
            "seed": seed,
            "direction": direction,
            "selected_p_lp": selected_fusion["p_lp"],
            "selected_contrastive_weight": selected["contrastive_weight"],
            "selected_alpha": selected["selected_alpha"],
            "fusion_candidates": fusion_candidates,
            "contrastive_candidates": contrastive,
            "candidate_sets": {
                "p_lp": P_LP_CANDIDATES,
                "lambda": CONTRASTIVE_CANDIDATES,
                "alpha": ALPHA_CANDIDATES,
            },
            "fusion_training_seed": fusion_seed,
            "fine_tuning_seed": train_seed,
            "selection_metric": "mean source-validation cross-entropy on fixed clean and perturbed samples",
            "script_sha256": h.digest(Path(__file__)),
            "target_evaluated": False,
        },
    )


def evaluate_one(dataset, seed, direction, source_root, output_root, load):
    meta, split = load(dataset, seed, direction)
    previous = source_root / dataset / f"seed{seed}_{direction}"
    run = output_root / dataset / previous.name
    z = np.load(previous / "features.npz", mmap_mode="r")["z"]
    model = BalancedFusion(len(split["enrolled"]), 0.0, input_dim=z.shape[1]).to(
        h.DEVICE
    )
    lock = json.loads((run / "source_lock.json").read_text(encoding="utf-8"))
    model.p_lp = lock["selected_p_lp"]
    model.drop_enabled = False
    model.load_state_dict(
        torch.load(run / "PC_MDNet.pt", map_location="cpu", weights_only=True)
    )
    probabilities = h.infer(model, z[split["target"]])
    probabilities = np.exp(probabilities - probabilities.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    np.savez_compressed(
        run / "PC_MDNet_prediction.npz",
        probability=probabilities,
        y_known=split["y_target"],
        known_index=split["target"],
        subject_known=meta["subject"][split["target"]],
    )
    metrics = {
        "dataset": dataset,
        "seed": seed,
        "direction": direction,
        **h.classification_metrics(probabilities, split["y_target"]),
    }
    dump(run / "PC_MDNet_metrics.json", metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("choi", "openbmi"), required=True)
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--directions", nargs="+", default=["D1toD2", "D2toD1"])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    source_root = (
        args.source_dir or (SOURCE_CHOI if args.dataset == "choi" else SOURCE_OPENBMI)
    ).resolve()
    cache_dir = (
        args.cache_dir or (CHOI_CACHE if args.dataset == "choi" else OPENBMI_CACHE)
    ).resolve()
    output_root = args.output_dir.resolve()
    h.OUT = output_root
    if args.dataset == "choi":
        load = get_data_loader("A", cache_dir)
        runs = [
            ("A", seed, direction)
            for seed in args.seeds
            for direction in args.directions
        ]
    else:
        load = get_data_loader("openbmi", cache_dir)
        runs = [
            (f"C{fold}", seed, direction)
            for fold in args.folds
            for seed in args.seeds
            for direction in args.directions
        ]
    if args.stage in {"train", "all"}:
        for dataset, seed, direction in runs:
            train_one(dataset, seed, direction, source_root, output_root, load)
    if args.stage in {"evaluate", "all"}:
        missing = [
            str(output_root / ds / f"seed{s}_{d}" / "source_lock.json")
            for ds, s, d in runs
            if not (output_root / ds / f"seed{s}_{d}" / "source_lock.json").exists()
        ]
        if missing:
            raise RuntimeError(
                "Target evaluation requires every source run to be locked: "
                + ", ".join(missing)
            )
        for dataset, seed, direction in runs:
            evaluate_one(dataset, seed, direction, source_root, output_root, load)


if __name__ == "__main__":
    main()
