# Data and model availability (release review pending)

The measurement study uses the krkCMd v1.1 dataset (Zenodo record 14568863, https://zenodo.org/records/14568863). Its dataset paper is DOI 10.1038/s41597-025-04485-z. The table contains 19,098 profiles, 501 brightness samples per profile and four experimental series. Manual reference widths are not assumed error-free. The original CSV has MD5 `310864b5e6628894bda052a89175ea51`.

The detector benchmark is a derived, group-separated single-class development dataset. Its archive SHA256 is `57068773a837e764fb016086ae1328c001d4d99a740a0acb1cce85fb41b75e87`. Original images, derivative dataset archives and detector weights are not imported by the consolidation script. Dataset provenance, image rights and pretrained-model licensing require separate review. Historical tracked assets are not automatically cleared for redistribution.

## Private archive layout used by the replay runners

- `Crack_Analysis_Research/10_Measurement_Dataset/krkCMd_table.csv`: original measurement table (DATASET_CSV).
- `Crack_Measurement_Research/14_Resolution_Robustness/canonical_resolution_baseline.csv`: frozen alignment and baseline (BASELINE_CSV).
- `Crack_Measurement_Research/07_Final_Selective_Framework/calibrated_policy_results.csv`: original calibration results (CALIBRATION_CSV).
- `Crack_Measurement_Research/08_Source_Images/Cross_Series_Models/`: eight frozen M3/R3 models.
- `Crack_Measurement_Research/12_Statistical_Robustness/`: original cluster-bootstrap evidence.
- `Crack_Measurement_Research/14_Resolution_Robustness/`: original feature evidence and degraded predictions.
- `Crack_Measurement_Research/10_Detector_Integration/`: archived RGB patches, geometry tables and profiles; integration replay also requires the original fold-1 model pair.

The replay runners contain explicit input checksums. Only trusted verified research checkpoints should be loaded. The aggregate result files are local publication candidates, not an authorization to redistribute the underlying data. Full archive-independent reproduction is not yet available from the repository alone. External CrackQuant work was a feasibility investigation only; no independent external width-accuracy experiment was completed.

A final public data/model release plan, source attribution and license review remain required before distribution. No public access to the private archives is implied.
