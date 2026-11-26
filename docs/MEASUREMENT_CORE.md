# Measurement core extraction

Nine functions were extracted without changing their bodies from the preserved
06_measurement_dataset_audit.ipynb. See SOURCE_EXTRACTION.json for exact
1-based cell and line locations and source hashes. Imports, package layout,
canonical_width_inputs and synthetic tests are newly authored glue.

Use the complete aligned matrix in original record order with the canonical
float64 Fortran-order wrapper before splitting by held-out fold. This preserves
 the convention investigated in cell 113, but does not by itself establish exact
replay in a new environment. Risk scores are ranking scores, not calibrated
probabilities. The 50 micrometre tolerance is an experimental threshold, not a
structural safety standard. The empirical calibration threshold has no transfer
guarantee. Degradation is a simulated sampling experiment, not optical validation.

Run from repository root:

    python -m unittest discover -s tests -p test_measurement_core.py -v

Synthetic tests do not require data, model weights, or GPU. They are not
independent validation or full reproduction. Nested cross-series training,
frozen checkpoint replay, calibration rotations, image processing, bootstrap,
and full resolution experiments still require separate orchestration.
