# Code Guide

This repository publishes the model implementation and main experiment source
code. Historical data caches, checkpoints, and manuscript figures or tables are
not included. Plotting scripts are maintained separately and are not part of
this repository.

## Main modules

- `models/pcmdnet.py`: multiresolution spatiotemporal encoder and branch-drop
  fusion head.
- `src/spectral.py`: log-power feature encoder.
- `src/pipeline.py`: shared 5536-to-256-to-128 fusion classifier.
- `src/partial_coherence.py`: differentiable partial-coherence transform.
- `experiments/experiment.py`: Choi source split, encoder training, and feature
  preparation.
- `experiments/run_openbmi.py`: OpenBMI identity-fold experiment for the paper's
  Dataset B. It uses seed-specific complementary identity folds and the shared
  encoder and feature-preparation routines.
- `experiments/train_final_model.py`: fusion training and MicroDrift fine-tuning.
  It selects `pLP`, the supervised-contrastive weight, and weight extrapolation
  using fixed source-session validation samples before target evaluation.

## Data handling

Training, validation, and model selection use source-session labels. The code
writes the source lock before it computes target metrics. Feature extraction
may process cached target trials earlier with the source-trained encoders; their
labels and scores are not used for training or model selection.

Preprocessing and cache-generation utilities are not part of this release.
Provide preprocessed caches separately in the expected layout: `experiment.py`
loads Choi data from `work/harmonized_33ch/cache/`, while `run_openbmi.py` loads
OpenBMI data from `experiments/openbmi_33ch/cache/` by default. `run_openbmi.py`
accepts `--cache-dir` for another location; the Choi driver uses its fixed path.

## Generated files

The scripts accept local dataset/cache paths and write artifacts under
`outputs/` and `work/`. These generated artifacts are ignored by Git and are not
part of this source-code release.
