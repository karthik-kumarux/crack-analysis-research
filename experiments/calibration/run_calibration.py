"""Optional CPU refit of the 12 calibration-transfer rotations."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
import pandas as pd
from crack_research.features import canonical_width_inputs
from crack_research.calibration_transfer import run_calibration_transfer, summarize_calibration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument("--historical-results", type=Path, required=True)
    a = p.parse_args()
    for path, algorithm, expected in [(a.dataset, 'md5', '310864b5e6628894bda052a89175ea51'), (a.baseline, 'sha256', '7233c48439711a924794df40d7e690fb2392a118c942d5b5958549743a230ef6')]:
        with path.open('rb') as f:
            if hashlib.file_digest(f, algorithm).hexdigest() != expected:
                raise RuntimeError(f'Unexpected source checksum: {path.name}')
    if a.output_dir.exists():
        raise FileExistsError('Use a new output directory; existing evidence is not overwritten')
    baseline = pd.read_csv(a.baseline, float_precision='round_trip')
    df = pd.read_csv(a.dataset)
    if len(df) != 19098 or not df.No.is_unique or len(baseline) != 19098 or not baseline.No.is_unique:
        raise ValueError('Unexpected dataset or baseline record count')
    df = df.set_index('No').loc[baseline.No]
    series = df.Series.to_numpy()
    np.testing.assert_array_equal(series, baseline.Series)
    refs = df.MANwidth.to_numpy(dtype=float)
    np.testing.assert_allclose(refs, baseline.MANwidth, atol=1e-9, rtol=0)
    X = canonical_width_inputs(df[[f'x{i}' for i in range(1,502)]].to_numpy(dtype=np.float64))
    if hashlib.sha256(a.historical_results.read_bytes()).hexdigest() != "bd304ca6ae5e6d03965ffbea1e44f7cdf30cb7e78c728b05baf338498d79fc5f":
        raise ValueError("Unexpected historical calibration checksum")
    historical = pd.read_csv(a.historical_results, float_precision='round_trip')
    keys = ['Test_Series', 'Calibration_Series']
    if len(historical) != 12 or historical.duplicated(keys).any():
        raise ValueError('Invalid historical rotation table')
    policy = run_calibration_transfer(X, refs, series, progress=lambda msg: print(msg, flush=True))
    summary = summarize_calibration(policy)
    old = historical.set_index(keys).loc[policy.set_index(keys).index]
    new = policy.set_index(keys)
    diff = {}
    for name in new.columns:
        x, y = new[name].to_numpy(float), old[name].to_numpy(float)
        finite = np.isfinite(x) & np.isfinite(y)
        diff[name] = {'max_abs_difference': float(np.max(np.abs(x[finite]-y[finite]))) if finite.any() else None,
                      'nan_pattern_equal': bool(np.array_equal(np.isnan(x), np.isnan(y)))}
    def counts(frame):
        abstain = frame.Test_Accepted == 0
        success = (~abstain) & (frame.Test_Failure_pct <= 5)
        return {'target_met': int(success.sum()), 'target_exceeded': int((~abstain & ~success).sum()), 'abstained': int(abstain.sum())}
    report = {'mode':'refit_not_frozen_replay','rotation_counts':counts(policy), 'historical_rotation_counts':counts(historical),'column_differences':diff}
    a.output_dir.mkdir(parents=True, exist_ok=False)
    policy.to_csv(a.output_dir/'calibrated_policy_results.csv', index=False)
    summary.to_csv(a.output_dir/'calibrated_policy_summary.csv')
    (a.output_dir/'calibration_refit_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
