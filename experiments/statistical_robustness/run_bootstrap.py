"""Replay original cluster bootstraps from checksum-verified stored predictions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from crack_research.bootstrap import cluster_bootstrap

HASHES = {
'14_Resolution_Robustness/original_feature_evidence.npz':'f2df2807bc6e856f5cc8bc4319db48b9b7660f78a3733080c59ea4996246d708',
'12_Statistical_Robustness/cluster_bootstrap_summary.csv':'a73a23b49f9216720e12cd0f31ab5e2a0c9a6cb6d5e0baa37103d8db244d0fba',
'12_Statistical_Robustness/image_cluster_bootstrap_summary.csv':'b8b2937fc73ecf2e94f497219b24115a0fe75e3be6d3adc45652b2a881a7d1f9',
'12_Statistical_Robustness/cluster_bootstrap_replicates.csv':'ca6273ab1dfdb50a3069ad806c54a08b829e3be885e972495bf0e1ff13c37079',
'12_Statistical_Robustness/image_bootstrap_replicates.npz':'4cd2365e6a3a882e03a3a6015552dcb78a2b33765c2f5cd76d874a623f601fe3'}

def digest(path,algorithm='sha256'):
    with path.open('rb') as f: return hashlib.file_digest(f,algorithm).hexdigest()

def compare(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.shape!=y.shape or not np.array_equal(np.isnan(x),np.isnan(y)):
        raise ValueError('Shape or missing-value mismatch')
    finite=np.isfinite(x)&np.isfinite(y)
    if not np.array_equal(np.isfinite(x),np.isfinite(y)) or np.isinf(x).any() or np.isinf(y).any(): raise ValueError('Invalid numerical comparison')
    diff=np.abs(x[finite]-y[finite]); maxdiff=float(diff.max()) if diff.size else 0.
    return {'max_absolute_difference':maxdiff,'passed':bool(maxdiff<=1e-9)}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve(); out=a.output_dir.resolve(); repo=Path(__file__).resolve().parents[2]
    if out.exists() or not out.is_relative_to(root/'Local_Research_Audit') or out.is_relative_to(repo): raise ValueError('Use a new directory under Local_Research_Audit')
    m=root/'Crack_Measurement_Research'; ds=root/'Crack_Analysis_Research/10_Measurement_Dataset/krkCMd_table.csv'
    if digest(ds,'md5')!='310864b5e6628894bda052a89175ea51': raise ValueError('Dataset hash mismatch')
    for rel,h in HASHES.items():
        if digest(m/rel)!=h: raise ValueError(f'Evidence hash mismatch: {rel}')
    with np.load(m/'14_Resolution_Robustness/original_feature_evidence.npz',allow_pickle=False) as z:
        ids=z['record_ids']; widths=z['original_widths']; risks=z['original_risks']
    df=pd.read_csv(ds,usecols=['No','Series','Image','Gridline','Stage','MANwidth'])
    if len(df)!=19098 or not df.No.is_unique or len(np.unique(ids))!=19098 or len(ids)!=19098: raise ValueError('Record count or ID mismatch')
    d=df.set_index('No').loc[ids].reset_index(); d['M3_width']=widths;d['R3_Ordinary']=risks
    if d.groupby(['Series','Image','Gridline']).ngroups!=3183 or d.groupby(['Series','Image']).ngroups!=36: raise ValueError('Cluster count mismatch')
    out.mkdir(parents=True,exist_ok=False); report={'models_refitted':False,'prediction_source':'original frozen prediction arrays','comparison_atol':1e-9,'comparisons':{}}
    for unit,name in [('location','cluster_bootstrap_summary.csv'),('image','image_cluster_bootstrap_summary.csv')]:
        table,names,draws,weights,overall=cluster_bootstrap(d,unit,progress=lambda x:print(x,flush=True))
        old=pd.read_csv(m/'12_Statistical_Robustness'/name,float_precision='round_trip');keys=['Scope','Metric']; cols=['Estimate','Bootstrap_P2_5','Bootstrap_P97_5','Valid_Replicates']
        old=old.set_index(keys).loc[table.set_index(keys).index]
        report['comparisons'][unit+'_summary']=compare(table[cols],old[cols]);table.to_csv(out/name,index=False)
        if unit=='image':
            with np.load(m/'12_Statistical_Robustness/image_bootstrap_replicates.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(names,z['series']);report['comparisons']['image_replicates']=compare(draws,z['replicates']);report['comparisons']['series_weights']=compare(weights,z['series_weights'])
        else:
            old=pd.read_csv(m/'12_Statistical_Robustness/cluster_bootstrap_replicates.csv',float_precision='round_trip');cols=['MAE_um','Failure_Rate_pct','R3_AUROC'];keys=['Scope','Replicate']
            idx=pd.MultiIndex.from_product([list(names)+['Overall'],range(1,1001)],names=keys)
            report['comparisons']['location_replicates']=compare(np.concatenate([*draws,overall]),old.set_index(keys).loc[idx,cols])
        print(table[table.Scope=='Overall'].to_string(index=False),flush=True)
    report['status']='PASSED' if all(x['passed'] for x in report['comparisons'].values()) else 'DIAGNOSTIC_MISMATCH'
    (out/'bootstrap_replay_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2));print('Audit:',out)
    if report['status']!='PASSED': raise SystemExit(1)

if __name__=='__main__':main()
