# Crack Analysis Research

## Reliability-Aware Crack-Width Estimation under Cross-Series and Spatial Resolution Shifts

An exploratory research framework for profile-based concrete crack-width estimation, tolerance-exceedance ranking, selective measurement and spatial resolution robustness.

## Research findings

- Learned crack-width estimator (M3) and reliability-ranking model (R3).
- Nested leave-one-series-out evaluation across four experimental series.
- Empirical threshold calibration and cross-series transfer analysis.
- Location- and image-level cluster bootstrap uncertainty analysis.
- Simulated spatial resolution degradation and exploratory detector-guided integration.

| Metric | Result |
|---|---:|
| Measurement profiles | 19,098 |
| Experimental series | 4 |
| Measurement MAE | 17.2500 micrometres |
| Measurement RMSE | 35.0376 micrometres |
| Macro reliability AUROC | 0.879547 |
| Within 50 micrometre tolerance | 91.7164% |
| Calibration rotations meeting empirical test target with nonzero coverage | 5 of 12 |
| Calibration rotations exceeding target | 6 of 12 |
| Complete abstention rotations | 1 of 12 |
| Resolution configurations | 21 |

## Repository structure

- `src/`: Modular research implementation.
- `experiments/`: Experiment runners.
- `configs/`: Experiment configurations.
- `results/`: Aggregate results and replay evidence.
- `tests/`: Synthetic unit tests.
- `docs/`: Methodology and reproducibility documentation.

## Installation and testing

Python 3.11 is the tested local version. From the repository root:

```bash
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
```

## Reproducibility

Frozen-model measurement, bootstrap, resolution and downstream integration replay checks passed on the tested Windows CPU environment. Feature reconstruction and baseline width predictions matched exactly; risk scores agreed within numerical tolerance. Both bootstrap replays matched exactly.

See [Reproducibility](docs/REPRODUCIBILITY.md) and [Data availability](docs/DATA_AVAILABILITY.md). Full experimental replay requires separately preserved research datasets and model assets. The CI workflow runs synthetic unit tests only.

## Limitations

The measurement evaluation is exploratory internal cross-series validation; physical specimen independence has not been established. Risk scores are not guaranteed calibrated probabilities. The 50 micrometre tolerance and 5% empirical calibration target are experimental choices, not engineering standards. Full nested and calibration model-refitting reproducibility, independent external measurement accuracy, fresh detector inference replay and complete end-to-end physical measurement validation remain unverified. Simulated resolution degradation does not establish performance on real lower-resolution cameras.

## Publication status

Manuscript in preparation. Novelty and public redistribution licensing review pending.
