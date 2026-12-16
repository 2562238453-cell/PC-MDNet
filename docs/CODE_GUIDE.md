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
- `src/features.py` and `src/partial_coherence.py`: partial-coherence feature
  construction.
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

OpenBMI and Choi use different electrode montages and split protocols. OpenBMI
uses F3/F4/PO9/PO10 for the four Choi electrodes absent from its montage. Its
cache builder records those substitutions, the two 50-trial task blocks in event
order, and the resample-filter-epoch order in `preprocessing_audit.json`.
Choi normalization is selected using source-session validation. OpenBMI uses
the archived per-trial, per-channel z-score preprocessing.

## Generated files

The scripts accept local dataset/cache paths and write artifacts under
`outputs/` and `work/`. These generated artifacts are ignored by Git and are not
part of this source-code release.
