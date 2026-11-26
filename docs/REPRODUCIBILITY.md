# Research-v2 reproducibility guide

This is an exploratory study of reliability-aware crack-width estimation under cross-series and simulated spatial-resolution shifts. The original detector project is historical; it is not the validated measurement pipeline. This branch is a local publication candidate, not a field-ready inspection system.

## Environment

Use Python 3.11 in an isolated environment. `requirements-research.txt` records the direct scientific dependencies observed when the local unit suite passed; it is not a complete transitive lock or a guarantee of identical retraining. The original Colab measurement environment used Python 3.13.18 and scikit-learn 1.6.1. See the replay reports for environment details. Detector training has a separate GPU/software provenance record in `docs/DETECTOR_TRAINING_PROVENANCE.md`.

```sh
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
```

The synthetic suite does not require private datasets or checkpoints. Run from the repository root. The original `requirements.txt` is retained for the historical implementation.

## Reproduction status

| Analysis | Status |
| --- | --- |
| Canonical 501-sample profile to 107 features | All 2,043,486 values exactly reproduced on Windows |
| Frozen M3 widths | All 19,098 exactly reproduced |
| Frozen R3 scores | All within 1e-7; maximum difference 2.22e-16 |
| Nested M3/R3 refitting | Synthetic orchestration tests passed; full refit not replayed |
| Calibration rotations | Synthetic orchestration tests passed; full refit not replayed |
| Location and image cluster bootstraps | Summary, replicate and weight comparisons exact |
| 21 spatial degradation configurations | Frozen prediction and table comparisons passed |
| Detector integration | Downstream components passed, using archived boxes, patches and profiles |

The measurement protocol is exploratory internal validation over four observed series. R3 scores rank tolerance-exceedance risk; they are not calibrated probabilities. The 50 micrometre tolerance and 5% empirical risk target are study choices, not engineering standards. The calibration transfer experiment attained the target in five rotations, exceeded it in six and abstained completely in one. Image-level bootstrap intervals are conditional on the fixed predictions and observed series; specimen independence is not established. Resolution degradation is a simulation, not an external optical validation. Fresh YOLO inference and full-strip resampling were not part of the integration replay, and physical end-to-end accuracy remains unverified.

## Replaying the original archive

The experiment runners currently expect the original research archive outside this Git repository. See `docs/DATA_AVAILABILITY.md`. Replace `ARCHIVE` and `NEW_OUTPUT` with the actual paths; every run must use a new output directory. Do not use arbitrary untrusted serialized models.

```sh
python experiments/statistical_robustness/run_bootstrap.py --root ARCHIVE --output-dir NEW_OUTPUT
python experiments/resolution_robustness/run_resolution.py --root ARCHIVE --output-dir NEW_OUTPUT
python experiments/detector_integration/run_components.py --root ARCHIVE --output-dir NEW_OUTPUT
```

The nested and calibration runners require the original CSV and canonical baseline CSV; the latter also requires the historical calibration results table. These commands **refit CPU models** and have not been replayed locally. They are optional and not part of the synthetic tests.

```sh
python experiments/cross_series/run_nested.py --dataset DATASET_CSV --baseline BASELINE_CSV --output-dir NEW_OUTPUT
python experiments/calibration/run_calibration.py --dataset DATASET_CSV --baseline BASELINE_CSV --historical-results CALIBRATION_CSV --output-dir NEW_OUTPUT
```

The preserved replay reports are under `results/reproducibility/`. Numerical results in `results/measurement/` and `results/detection/` are historical evidence; see `results/EVIDENCE_MANIFEST.json` for provenance and checksums. Local checks do not constitute a public release or a clean-room reproduction from a fresh clone.
