# PC-MDNet

PC-MDNet combines a multiresolution spatiotemporal encoder, log-power and
partial-coherence features, branch-drop fusion, and MicroDrift fine-tuning.
This repository contains the model and main experiment scripts. Baseline and
ablation scripts are in `PC-MDNet_对比与消融实验_GitHub.zip`. Data, checkpoints,
preprocessing and cache-generation scripts, plotting scripts, and generated
figures or tables are not included. Prepare the dataset caches separately.

## Install

Python 3.10 or later is required. Install PyTorch for your platform, then run:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Choi

Provide the preprocessed Choi cache under
`work/harmonized_33ch/cache/A/`, then run the experiments:

```bash
python experiments/experiment.py --datasets A --stage train
python experiments/train_final_model.py --dataset choi --stage all
```

The first stage writes source features under `outputs/harmonized_33ch/A/`.
The final stage writes the selected model, predictions, and metrics under
`outputs/final_model/A/`.

## OpenBMI

Provide the preprocessed OpenBMI cache under
`experiments/openbmi_33ch/cache/`, then run the experiments:

```bash
python experiments/run_openbmi.py --stage train
python experiments/train_final_model.py --dataset openbmi --stage all
```

`run_openbmi.py` accepts `--cache-dir` for an alternate cache location. The
Choi driver uses the path shown above; `train_final_model.py` also accepts
`--cache-dir` for its final fusion stage.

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
