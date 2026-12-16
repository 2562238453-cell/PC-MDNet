"""Train source encoders and prepare Choi features for PC-MDNet."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "models"
SRC = ROOT / "src"
sys.path[:0] = [str(OLD), str(SRC)]
import pcmdnet as arch  # noqa: E402

from common import classification_metrics as classification_metrics  # noqa: E402
from common import seed_everything, split_roles  # noqa: E402
from spectral import SpectralStatisticalEncoder  # noqa: E402

OUT = ROOT / "outputs/harmonized_33ch"
CACHE = ROOT / "work/harmonized_33ch/cache"
RUNNER_SCRIPT = Path(__file__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), device=DEVICE, dtype=dtype)


def logits(model, x):
    y = model(x)
    return y["logits"] if isinstance(y, dict) else y


def infer(model, x, embedding=False):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            batch = tensor(x[start : start + 256])
            if isinstance(model, SpectralStatisticalEncoder):
                y = model(batch)["embedding" if embedding else "logits"]
            elif embedding:
                y = model(batch, return_embedding=True)
            else:
                y = logits(model, batch)
            out.append(y.cpu().numpy())
    return np.concatenate(out)


def load(ds, seed, direction):
    meta = dict(np.load(CACHE / ds / "metadata.npz"))
    source, target = (1, 2) if direction == "D1toD2" else (2, 1)
    if ds != "A":
        raise ValueError(f"Unknown Choi dataset key: {ds}")
    bg, _, en, _ = split_roles(meta["subject"], seed)
    trainblocks = [1]
    valblock = 2
    subjects = meta["subject"]
    day = meta["day"]
    block = meta["block"]
    tr = np.flatnonzero(
        np.isin(subjects, en) & (day == source) & np.isin(block, trainblocks)
    )
    va = np.flatnonzero(np.isin(subjects, en) & (day == source) & (block == valblock))
    te = np.flatnonzero(np.isin(subjects, en) & (day == target))
    le = LabelEncoder().fit(en)
    assert (
        not np.intersect1d(tr, va).size
        and not np.intersect1d(tr, te).size
        and not np.intersect1d(va, te).size
    )
    assert not np.intersect1d(bg, en).size
    return meta, dict(
        background=bg,
        enrolled=en,
        train=tr,
        val=va,
        target=te,
        y_train=le.transform(subjects[tr]),
        y_val=le.transform(subjects[va]),
        y_target=le.transform(subjects[te]),
        source=source,
        target_session=target,
    )


def prepare(ds, s, run):
    records = []
    # Use the same validation probe to select signal normalization for each run.
    for mode in ["amplitude", "trial_zscore"]:
        x = np.load(CACHE / ds / f"raw_{mode}.npy", mmap_mode="r")
        x = np.asarray(x, dtype="float32").copy()
        x -= x.mean(-1, keepdims=True)
        rms = (
            float(np.sqrt(np.mean(x[s["train"]].astype("float64") ** 2)))
            if mode == "amplitude"
            else 1.0
        )
        x /= max(rms, 1e-8)
        ep = np.load(CACHE / ds / f"epc_{mode}.npy")
        f = np.fft.rfftfreq(600, 1 / 200)
        spec = abs(np.fft.rfft(x, axis=-1)) ** 2
        power = np.stack(
            [
                np.log1p(spec[:, :, (f >= a) & (f < b)].mean(-1))
                for a, b in [(4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
            ],
            -1,
        ).reshape(len(x), -1)
        feat = np.concatenate([power, ep], 1)
        sc = StandardScaler().fit(feat[s["train"]])
        clf = RidgeClassifier(alpha=10).fit(
            sc.transform(feat[s["train"]]), s["y_train"]
        )
        acc = float(clf.score(sc.transform(feat[s["val"]]), s["y_val"]))
        records.append(dict(mode=mode, source_probe_acc=acc, source_scalar_rms=rms))
    selected = max(
        records, key=lambda r: (r["source_probe_acc"], r["mode"] == "amplitude")
    )
    dump(
        run / "preprocessing_selection.json",
        dict(
            candidates=records,
            selected=selected,
            criterion="fixed RidgeClassifier(alpha10) on log-band-power+PC source blocked validation",
            target_used=False,
        ),
    )
    x = np.load(CACHE / ds / f"raw_{selected['mode']}.npy").copy()
    x -= x.mean(-1, keepdims=True)
    x /= max(selected["source_scalar_rms"], 1e-8)
    ep = np.load(CACHE / ds / f"epc_{selected['mode']}.npy")
    return x, ep, selected


def fit_classifier(model, x, s, seed, run, name, epochs=180, batch=64, noise=0.0):
    file = run / (name + ".pt")
    record = run / (name + "_training.json")
    if file.exists() and record.exists():
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        return model, json.loads(record.read_text())
    seed_everything(seed)
    model = model.to(DEVICE)
    xt = tensor(x[s["train"]])
    yt = tensor(s["y_train"], torch.long)
    xv = tensor(x[s["val"]])
    yv = tensor(s["y_val"], torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", patience=5, factor=0.5
    )
    best = float("inf")
    wait = 0
    history = []
    starttime = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), device=DEVICE)
        for start in range(0, len(xt), batch):
            ix = perm[start : start + batch]
            xb = xt[ix]
            if noise:
                xb = xb + noise * torch.randn_like(xb)
            output = model(xb)
            pred = output["logits"] if isinstance(output, dict) else output
            loss = F.cross_entropy(pred, yt[ix])
            if isinstance(output, dict):
                loss = loss + 1e-4 * output["sep_loss"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        model.eval()
        with torch.no_grad():
            vv = torch.cat(
                [logits(model, xv[a : a + 256]) for a in range(0, len(xv), 256)]
            )
            score = float(F.cross_entropy(vv, yv))
            acc = float((vv.argmax(1) == yv).float().mean())
        history.append(dict(epoch=epoch, source_nll=score, source_acc=acc))
        scheduler.step(score)
        if score < best - 1e-8:
            best = score
            beststate = state(model)
            bestepoch = epoch
            wait = 0
        else:
            wait += 1
        if epoch % 10 == 0:
            print(
                "FIT",
                run.parent.name,
                run.name,
                name,
                epoch,
                round(score, 4),
                round(acc, 4),
                flush=True,
            )
        if wait >= 20:
            break
    model.load_state_dict(beststate)
    model.eval()
    torch.save(beststate, file)
    info = dict(
        best_epoch=bestepoch,
        source_nll=best,
        seconds=time.time() - starttime,
        history=history,
    )
    dump(record, info)
    if hasattr(model, "drop_enabled"):
        model.drop_enabled = False
    return model, info


def fit_run(ds, seed, direction):
    run = OUT / ds / f"seed{seed}_{direction}"
    run.mkdir(parents=True, exist_ok=True)
    feature_lock = run / "source_features_locked.json"
    split_script = SRC / "openbmi_folds.py" if ds.startswith("C") else Path(__file__)
    dependencies = [
        Path(arch.__file__),
        SRC / "spectral.py",
        SRC / "pipeline.py",
        SRC / "common.py",
        RUNNER_SCRIPT,
    ]
    dependency_hashes = {str(path): digest(path) for path in dependencies}
    if (run / "features.npz").exists() and feature_lock.exists():
        locked = json.loads(feature_lock.read_text(encoding="utf-8"))
        if (
            locked.get("feature_dim") == 5536
            and locked.get("feature_extraction_script_sha256") == digest(Path(__file__))
            and locked.get("split_script_sha256") == digest(split_script)
            and locked.get("dependency_sha256") == dependency_hashes
        ):
            return
    meta, s = load(ds, seed, direction)
    source_split = {key: value for key, value in s.items() if key != "y_target"}
    np.savez_compressed(run / "split.npz", **source_split)
    x, ep, prep = prepare(ds, s, run)
    seed0 = 20261002 + seed * 100 + s["source"]
    print("PREPARED", ds, seed, direction, prep, flush=True)
    n_channels = int(x.shape[1])
    seed_everything(seed0 + 1)
    st = arch.MultiResST(len(s["enrolled"]), channels=n_channels).to(DEVICE)
    st, _ = fit_classifier(
        st, x, s, seed0 + 1, run, "ST_encoder", epochs=180, noise=0.01
    )
    seed_everything(seed0 + 2)
    freqs = (
        [
            5,
            5.5,
            6,
            6.5,
            21,
            21.5,
            22,
            22.5,
            40,
            40.5,
            41,
            41.5,
            10,
            11,
            12,
            13,
            42,
            43,
            44,
            45,
            80,
            81,
            82,
            83,
            15,
            16,
            17,
            18,
            24,
            25,
            26,
            27,
        ]
        if ds == "A"
        else np.r_[np.linspace(8, 15.8, 20), np.linspace(16, 31.6, 12)].tolist()
    )
    lp = SpectralStatisticalEncoder(
        n_channels=n_channels,
        n_classes=len(s["enrolled"]),
        f_init=freqs,
        use_harmonic=False,
        use_snr=False,
        use_freq_gate=True,
        use_ch_gate=True,
        use_stat_gate=False,
    ).to(DEVICE)
    lp, _ = fit_classifier(
        lp, x, s, seed0 + 2, run, "LP_encoder", epochs=120, batch=128, noise=0.02
    )
    features = np.concatenate([infer(st, x, True), infer(lp, x, True), ep], 1).astype(
        "float32"
    )
    sc = StandardScaler().fit(features[s["train"]])
    z = sc.transform(features).astype("float32")
    np.savez_compressed(
        run / "features.npz", z=z, scaler_mean=sc.mean_, scaler_scale=sc.scale_
    )
    dump(
        feature_lock,
        dict(
            dataset=ds,
            seed=seed,
            direction=direction,
            preprocessing=prep,
            feature_dim=int(features.shape[1]),
            feature_extraction_script_sha256=digest(Path(__file__)),
            split_script_sha256=digest(split_script),
            dependency_sha256=dependency_hashes,
            target_evaluated=False,
            selection_scope="source session only",
        ),
    )
    del st, lp
    torch.cuda.empty_cache()
    print("SOURCE_FEATURES_LOCKED", ds, seed, direction, flush=True)


def protocol():
    dependencies = [
        Path(arch.__file__),
        SRC / "spectral.py",
        SRC / "pipeline.py",
        SRC / "common.py",
    ]
    return dict(
        datasets={"A": "Choi cross-day"},
        seeds=[0, 1, 2],
        directions=["D1toD2", "D2toD1"],
        channels=[
            "Fp1",
            "Fp2",
            "AF4",
            "AF3",
            "F5",
            "Fz",
            "FC1",
            "FC5",
            "F6",
            "FC2",
            "FC6",
            "C4",
            "Cz",
            "C3",
            "CP1",
            "CP2",
            "CP6",
            "P8",
            "P4",
            "Pz",
            "POz",
            "PO4",
            "PO8",
            "O2",
            "Oz",
            "O1",
            "PO3",
            "P3",
            "CP5",
            "P7",
            "PO7",
            "T7",
            "T8",
        ],
        window="stimulus onset+0 to+3s,200Hz",
        selection="preprocessing and feature checkpoints selected using source-session validation only",
        preprocessing="Ridge(alpha10) source-only validation chooses amplitude-preserving scalar RMS or channel trial zscore",
        source_validation={"A": "block1 training,block2 validation within source day"},
        front_end="multires ST, log-power, and fixed partial-coherence source features",
        target_used_for_selection=False,
        script_sha256=digest(Path(__file__)),
        dependency_sha256={str(p): digest(p) for p in dependencies},
        versions={"torch": torch.__version__, "numpy": np.__version__},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["lock", "train"], default="train")
    p.add_argument("--datasets", nargs="+", choices=["A"], default=["A"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = protocol()
    path = OUT / "protocol.json"
    if not path.exists() or json.loads(path.read_text()) != cfg:
        dump(path, cfg)
    if args.stage == "lock":
        print("PROTOCOL_LOCKED", flush=True)
        return
    runs = list(itertools.product(args.datasets, [0, 1, 2], ["D1toD2", "D2toD1"]))
    for ds, seed, direction in runs:
        fit_run(ds, seed, direction)


if __name__ == "__main__":
    main()
