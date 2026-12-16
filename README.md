# PC-MDNet

PC-MDNet combines a multiresolution spatiotemporal encoder, log-power and
partial-coherence features, branch-drop fusion, and MicroDrift fine-tuning.
This repository contains the model and main experiment scripts. Baseline and
ablation scripts are in `PC-MDNet_对比与消融实验_GitHub.zip`. Data, checkpoints,
plotting scripts, and generated figures or tables are not included.

## Install

Python 3.10 or later is required. Install PyTorch for your platform, then run:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Choi

Download the public Choi dataset archive, then build the cache:

```bash
python experiments/build_cache.py --dataset A --choi-archive /path/to/mrk-and-cnt_datasets.tar.gz
python experiments/experiment.py --datasets A --stage train
python experiments/train_final_model.py --dataset choi --stage all
```

The first stage writes source features under `outputs/harmonized_33ch/A/`.
The final stage writes the selected model, predictions, and metrics under
`outputs/final_model/A/`.

## OpenBMI

Download the OpenBMI BIDS/EDF archive and build the raw cache plus
partial-coherence features:

```bash
python src/openbmi_cache.py --bids-zip /path/to/openbmi-bids.zip --cache-dir experiments/openbmi_33ch/cache
python src/features.py --cache-dir experiments/openbmi_33ch/cache
python experiments/run_openbmi.py --stage train
python experiments/train_final_model.py --dataset openbmi --stage all
```

This uses two complementary identity folds, three seeds, and both session
directions. Source features are written under `outputs/openbmi/`; final
source-selected checkpoints, predictions, and metrics are written under
`outputs/final_model/`.

The first stage trains the spatiotemporal and log-power encoders and writes
source-standardized features. The final-model stage trains fusion candidates
with spatiotemporal drop probability 0.5 and log-power drop probabilities
{0, 0.25, 0.5}; it then selects the supervised-contrastive weight from
{0, 0.1} and interpolation/extrapolation coefficient from {0.5, 1, 1.5} using
the same fixed source-validation perturbations. Target-session data are used
only for the final evaluation.

## Dataset labels

`experiments/run_openbmi.py` runs the paper's OpenBMI protocol.
`experiments/experiment.py` runs Choi cross-day experiments. Dataset B in the
paper is OpenBMI and is handled by the separate `experiments/run_openbmi.py`
entry point.

See [`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md) for the module list.

## License

MIT. See [`LICENSE`](LICENSE).
