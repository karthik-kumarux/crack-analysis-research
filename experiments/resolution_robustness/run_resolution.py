"""Replay all 21 resolution configurations using trusted frozen fold models."""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from crack_research.features import canonical_width_inputs
from crack_research.resolution_experiment import iter_resolution,summarize

HASHES = {'08_Source_Images/Cross_Series_Models/M3_fold1.joblib': 'fe2e48dd1bbcee5d0e3a851a2748ef852acae2295c7e1719b930146279933e70', '08_Source_Images/Cross_Series_Models/M3_fold2.joblib': '2a05a8ef16759c72d0053af643026445f3ec450f6b3f807b6c683eb1dbca2ba9', '08_Source_Images/Cross_Series_Models/M3_fold3.joblib': '51ab46242bd14b1b28dff0b97214b15a51cb1798a89213089189457988001394', '08_Source_Images/Cross_Series_Models/M3_fold4.joblib': 'c5d21ba910dea38586d18a6874d9545ce054409f272c3625ec528224ff67307e', '08_Source_Images/Cross_Series_Models/R3_fold1.joblib': '3b37311d4247216d7c82445ad1137e003dc753de3553dcee50a3ca806aba83e4', '08_Source_Images/Cross_Series_Models/R3_fold2.joblib': '64129293fc754ecb963b3a8baddadbf98020045d078f467cfa22743d546ba54a', '08_Source_Images/Cross_Series_Models/R3_fold3.joblib': '62814fb7c14d5cf3aed18e80820d96cc75309b4f9f7b5bbc132e0bb2163bcbfb', '08_Source_Images/Cross_Series_Models/R3_fold4.joblib': '2e4568845a448a114bd7d4a5e509c301bcbf7effb7c4abb3b9029188509d476f', '14_Resolution_Robustness/Degraded_Predictions/factor_01_phase_00.npz': '329a29986a60750dda3b6cfb00ed1edfa1bbf2038657a1072dee20404c2b3607', '14_Resolution_Robustness/Degraded_Predictions/factor_02_phase_00.npz': '8e39ddde3d3748ae72fff6347f54aefa34b7c34728141d7ca66632e152b29301', '14_Resolution_Robustness/Degraded_Predictions/factor_02_phase_25.npz': 'd64bfd80df5ce1c0a3b606890a5e614a25e850c011a9019601fb5c93c2a46b7a', '14_Resolution_Robustness/Degraded_Predictions/factor_02_phase_50.npz': '5e647e8cf15421ff8da86c4e8ae587ebea0b48ecc2bc11100c49fa9c3e0f73e5', '14_Resolution_Robustness/Degraded_Predictions/factor_02_phase_75.npz': 'a20073010a5e401b93f6b6b690d74caa95bb32b0c3aabd3fa5fb3e0ed5054acf', '14_Resolution_Robustness/Degraded_Predictions/factor_05_phase_00.npz': '0c0ed0f2a53fee59f5ca7c8b4e82329ae29c9426ab3d73698f52518d75cffcf8', '14_Resolution_Robustness/Degraded_Predictions/factor_05_phase_25.npz': '54fc57ea96a2aa1b94a5332a37bcc346dcfdcbc41c690785b683f005e4d9cf4d', '14_Resolution_Robustness/Degraded_Predictions/factor_05_phase_50.npz': 'e9b39ffc340a52c09f5256bbf68f614110dfbcc61e0d951bae3666e2ddf7e5aa', '14_Resolution_Robustness/Degraded_Predictions/factor_05_phase_75.npz': 'f4b5cb98502dd8c31185bfa5e49ea425caa3442a32e8d9a5abb52159049db994', '14_Resolution_Robustness/Degraded_Predictions/factor_10_phase_00.npz': '0986fa534c20676099f9e08588ba47e0b61faf98272a119f0260afd69614a2a9', '14_Resolution_Robustness/Degraded_Predictions/factor_10_phase_25.npz': '78f78c00888f13f9a474a33e66a96dba862aec9c1a003e37e560383af0d53520', '14_Resolution_Robustness/Degraded_Predictions/factor_10_phase_50.npz': '7599d0c9a2154c1d467ac1113e7b7a981f23666faa31b4adf977d12387599a2d', '14_Resolution_Robustness/Degraded_Predictions/factor_10_phase_75.npz': 'ec6dc031200f7055c45e368f3adbdb5aacb4cacbbe8b6dae0847a3c02dd21581', '14_Resolution_Robustness/Degraded_Predictions/factor_15_phase_00.npz': 'd4906c46be3cb876ecc3ea24216c2ebce5fa8fdeeb10390276f29ccf1efdfe13', '14_Resolution_Robustness/Degraded_Predictions/factor_15_phase_25.npz': 'f1ff7cf230a13c93ce5b7929454876d2cef97be3397a9004b5be4c89e30e2ebe', '14_Resolution_Robustness/Degraded_Predictions/factor_15_phase_50.npz': '464dc47ab19f7d9d3505d00ccb466480df0ddb9fa5a039e2e462514744978aa8', '14_Resolution_Robustness/Degraded_Predictions/factor_15_phase_75.npz': '2a88ac96c8926b80caf79b5ecd5bc328b77eb7e8d879137dce4596d33cb14466', '14_Resolution_Robustness/Degraded_Predictions/factor_20_phase_00.npz': '044e1b601cc4cdbb3f2f2a96d166d1f65fe3e995fb4374a0a6c557cb0a65ea59', '14_Resolution_Robustness/Degraded_Predictions/factor_20_phase_25.npz': '8fdef351b2eb9a9960105cd3d90e763433a04f4780b154593ffd89ffdc0c8394', '14_Resolution_Robustness/Degraded_Predictions/factor_20_phase_50.npz': '60436046dd963c32a438a7358412cd58d38248535f24b3f75be8492eb9851587', '14_Resolution_Robustness/Degraded_Predictions/factor_20_phase_75.npz': '3f3c056d9ed907c8618dfe2a541789835ef34a97a554b0cb353da500b7db00ef', '14_Resolution_Robustness/canonical_resolution_baseline.csv': '7233c48439711a924794df40d7e690fb2392a118c942d5b5958549743a230ef6', '14_Resolution_Robustness/original_feature_evidence.npz': 'f2df2807bc6e856f5cc8bc4319db48b9b7660f78a3733080c59ea4996246d708', '14_Resolution_Robustness/resolution_configuration_results.csv': 'eeb128bb5b5a3912ff5a49cf691efb72ccbe935b03ab9c70d1b245c0435429c1', '14_Resolution_Robustness/resolution_factor_summary.csv': '2f3b314297588282e5e26f15cbb45abc2c1d2d22eedc6f74a28deb43795bc9ad', '14_Resolution_Robustness/resolution_series_results.csv': 'd289638378811e7127880f19a00f8b5b68e9182d7ecbf163f277d84af852c1d7'}
SERIES = {1: 'CMd_0.23_20mths', 2: 'CMd_0.23_2mths', 3: 'CMd_0.28_20mths', 4: 'CMd_0.28_2mths'}
COUNTS = {1: 5844, 2: 3936, 3: 2292, 4: 7026}


def digest(path,algorithm='sha256'):
    with path.open('rb') as f: return hashlib.file_digest(f,algorithm).hexdigest()

def compare(actual,expected,atol):
    a,b=np.asarray(actual,float),np.asarray(expected,float)
    if a.shape!=b.shape or not np.array_equal(np.isnan(a),np.isnan(b)) or np.isinf(a).any() or np.isinf(b).any(): raise ValueError('Shape or nonfinite mismatch')
    d=np.abs(a[np.isfinite(a)]-b[np.isfinite(b)])
    return dict(values=int(d.size),exact_matches=int((d==0).sum()),max_absolute_difference=float(d.max()) if d.size else 0.,mismatches_above_atol=int((d>atol).sum()),atol=atol,passed=bool((d<=atol).all()))

def compare_table(new,old):
    if list(new.columns)!=list(old.columns) or new.shape!=old.shape: raise ValueError('Table schema mismatch')
    numeric=list(new.select_dtypes(include='number').columns)
    for c in new.columns:
        if c not in numeric: np.testing.assert_array_equal(new[c],old[c])
    return compare(new[numeric],old[numeric],1e-9)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
    root=a.root.resolve();out=a.output_dir.resolve();repo=Path(__file__).resolve().parents[2]
    if out.exists() or not out.is_relative_to(root/'Local_Research_Audit') or out.is_relative_to(repo): raise ValueError('Use new private audit directory')
    m=root/'Crack_Measurement_Research';res=m/'14_Resolution_Robustness';ds=root/'Crack_Analysis_Research/10_Measurement_Dataset/krkCMd_table.csv'
    if digest(ds,'md5')!='310864b5e6628894bda052a89175ea51': raise ValueError('Dataset MD5 mismatch')
    for path,h in HASHES.items():
        if digest(m/path)!=h: raise ValueError('Evidence hash mismatch: '+path)
    print('Verified original dataset and',len(HASHES),'evidence assets.',flush=True)
    with np.load(res/'original_feature_evidence.npz',allow_pickle=False) as z: ids=z['record_ids'].copy()
    baseline=pd.read_csv(res/'canonical_resolution_baseline.csv',float_precision='round_trip')
    np.testing.assert_array_equal(baseline.No,ids)
    df=pd.read_csv(ds)
    if len(df)!=19098 or not df.No.is_unique or ids.shape!=(19098,) or len(np.unique(ids))!=19098: raise ValueError('Dataset ID mismatch')
    aligned=df.set_index('No').loc[ids];folds=baseline.Evaluation_Fold.to_numpy();series=aligned.Series.to_numpy();refs=aligned.MANwidth.to_numpy(float)
    np.testing.assert_array_equal(series,baseline.Series);np.testing.assert_allclose(refs,baseline.MANwidth,atol=1e-9,rtol=0)
    for fold,s in SERIES.items():
        if int((folds==fold).sum())!=COUNTS[fold] or not (series[folds==fold]==s).all(): raise ValueError('Fold mismatch')
    profiles=np.asfortranarray(aligned[[f'x{i}' for i in range(1,502)]].to_numpy(dtype=np.float64))
    del df,aligned
    models={}
    for fold in SERIES:
        w=joblib.load(m/f'08_Source_Images/Cross_Series_Models/M3_fold{fold}.joblib');r=joblib.load(m/f'08_Source_Images/Cross_Series_Models/R3_fold{fold}.joblib')
        if w.n_features_in_!=107 or r.n_features_in_!=108 or list(r.classes_)!=[0,1]: raise ValueError('Model schema mismatch')
        models[fold]=(w,r)
    def predict(p):
        x=canonical_width_inputs(p);w=np.full(len(p),np.nan);r=w.copy()
        with threadpool_limits(limits=2):
            for fold,(wm,rm) in models.items():
                idx=np.flatnonzero(folds==fold);w[idx]=np.maximum(wm.predict(x[idx]),0);r[idx]=rm.predict_proba(np.column_stack([w[idx],x[idx]]))[:,1]
        return w,r
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status='INCOMPLETE',models_refitted=False,environment={'python':platform.python_version(),'platform':platform.platform(),**{k:md.version(k) for k in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl']}},configurations=[],tables={})
    rows=[];per_series=[]
    def save_report(): (out/'resolution_replay_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    try:
        for row,subs,w,r in iter_resolution(profiles,refs,folds,series,predict):
            cid=row['Configuration']
            with np.load(res/'Degraded_Predictions'/f'{cid}.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['record_ids'],ids)
                np.testing.assert_allclose(z['reference_widths'],refs,atol=1e-9,rtol=0)
                if float(z['factor'])!=row['Factor'] or float(z['phase'])!=row['Phase']: raise ValueError('Configuration metadata mismatch')
                wc=compare(w,z['width_predictions'],1e-6);rc=compare(r,z['risk_scores'],1e-7)
                changes=int(np.count_nonzero((np.abs(w-refs)>50)!=(np.abs(z['width_predictions']-refs)>50)))
            result=dict(configuration=cid,width=wc,risk=rc,failure_status_changes=changes,passed=wc['passed'] and rc['passed'] and changes==0)
            report['configurations'].append(result);rows.append(row);per_series.extend(subs);save_report()
            print(f"[{len(rows)}/21] {cid} | MAE={row['MAE_um']:.6f} | AUROC={row['Macro_AUROC']:.6f} | width mismatches={wc['mismatches_above_atol']} | risk mismatches={rc['mismatches_above_atol']} | failure changes={changes}",flush=True)
        if len(rows)!=21 or len(per_series)!=84: raise ValueError('Incomplete configurations')
        config=pd.DataFrame(rows);tables={'resolution_configuration_results.csv':config,'resolution_series_results.csv':pd.DataFrame(per_series),'resolution_factor_summary.csv':summarize(config)}
        for name,table in tables.items():
            old=pd.read_csv(res/name,float_precision='round_trip');report['tables'][name]=compare_table(table,old);table.to_csv(out/name,index=False)
        report['profile_evaluations']=int(config.Profiles.sum());report['status']='PASSED' if all(c['passed'] for c in report['configurations']) and all(c['passed'] for c in report['tables'].values()) else 'DIAGNOSTIC_MISMATCH'
        print(tables['resolution_factor_summary.csv'].to_string(index=False),flush=True)
    except Exception as e:
        report['error']=f'{type(e).__name__}: {e}';raise
    finally:
        save_report();print('Audit:',out/'resolution_replay_report.json');print('FINAL STATUS:',report['status'])
    if report['status']!='PASSED': raise SystemExit(1)

if __name__=='__main__':main()
