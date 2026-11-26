# Detector Training Provenance

## Experiment

The development detector was trained using YOLOv8n
for 50 completed epochs.

Training was interrupted after epoch 21 and resumed
from epoch 22 using a preserved checkpoint.

## Configuration verification

The core training parameters were cross-checked
against four checkpoint metadata records:

- Recovery checkpoint after 21 completed epochs
- Final best checkpoint
- Final last checkpoint
- Epoch 45 intermediate checkpoint

All inspected core hyperparameters agreed.

## Historical configuration discrepancy

A subsequently saved args.yaml reported 100 epochs,
automatic optimizer selection and random seed 0.

These values contradict the preserved training
configurations and internal checkpoint metadata.

The conflicting YAML is retained in the private
research archive and is not used as the authoritative
baseline training specification.

## Portable configuration

configs/detection/baseline_train.yaml contains the
corroborated core training parameters.

Dataset paths, device selection, additional defaults
and environment configuration must be supplied
separately.

## Reproducibility limitations

Checkpoint metadata verification does not establish
bitwise reproducibility of model retraining across
different software versions or hardware.

The recovered history contains 50 epochs, with
epoch 46 achieving the highest recorded mAP50-95.

The detector evaluation and original experimental
evidence remain unchanged.
