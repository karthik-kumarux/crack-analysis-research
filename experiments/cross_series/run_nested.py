"""Optional CPU refit of the primary nested M3/R3 experiment (not frozen replay)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
import pandas as pd
from crack_research.features import canonical_width_inputs
from crack_research.nested import run_nested
from crack_research.metrics import evaluate_resolution_predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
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
    widths, risks, folds, inner = run_nested(X, refs, series, progress=lambda msg: print(msg, flush=True))
    np.testing.assert_array_equal(folds, baseline.Evaluation_Fold)
    out = pd.DataFrame({'No':baseline.No,'Series':series,'Evaluation_Fold':folds,'MANwidth':refs,'Width_um':widths,'R3_Score':risks})
    inner_df = pd.DataFrame(inner, columns=['Outer_Fold','Record_Position','Predicted_Width','Absolute_Error','Unreliable'])
    inner_df.insert(1,'No',baseline.No.to_numpy()[inner_df.Record_Position.to_numpy()])
    metrics = {k:float(v) for k,v in evaluate_resolution_predictions(refs,widths,risks,folds).items()}
    wdiff = abs(widths-baseline.Width_um.to_numpy()); rdiff = abs(risks-baseline.R3_Score.to_numpy())
    report = {'mode':'refit_not_frozen_replay','metrics':metrics,'width_max_difference_um':float(wdiff.max()),'risk_max_difference':float(rdiff.max()),'width_above_atol':int((wdiff>1e-6).sum()),'risk_above_atol':int((rdiff>1e-7).sum()),'failure_status_changes':int(np.count_nonzero((abs(widths-refs)>50)!=(abs(baseline.Width_um.to_numpy()-refs)>50)))}
    a.output_dir.mkdir(parents=True, exist_ok=False)
    out.to_csv(a.output_dir/'nested_predictions.csv',index=False)
    inner_df.to_csv(a.output_dir/'inner_oof.csv',index=False)
    (a.output_dir/'refit_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Refit completed; compare against frozen evidence before interpreting.')

if __name__=='__main__': main()
