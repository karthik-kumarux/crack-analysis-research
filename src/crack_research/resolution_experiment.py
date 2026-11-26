"""Frozen-model spatial degradation orchestration, adapted from notebook cells 115–116."""
import numpy as np
import pandas as pd
from .resolution import degrade_profiles
from .metrics import evaluate_resolution_predictions

CONFIGS = tuple((f,p) for f in (1,2,5,10,15,20) for p in ((0.,) if f==1 else (0.,.25,.5,.75)))

def config_id(f,p):
    return f'factor_{f:02d}_phase_{int(p*100):02d}'

def iter_resolution(profiles, refs, folds, series, predict):
    """Process the entire matrix before fold slicing inside predict()."""
    profiles=np.asfortranarray(profiles,dtype=np.float64)
    refs,folds,series=map(np.asarray,(refs,folds,series))
    n=len(profiles)
    if profiles.shape!=(n,501) or any(x.shape!=(n,) for x in (refs,folds,series)) or set(folds)!={1,2,3,4} or not np.isfinite(profiles).all() or not np.isfinite(refs).all():
        raise ValueError('Invalid profile matrix or fold mapping')
    for k in range(1,5):
        if len(np.unique(series[folds==k]))!=1: raise ValueError('Ambiguous series mapping')
    for f,p in CONFIGS:
        degraded=degrade_profiles(profiles,f,p)
        if degraded.shape!=profiles.shape or not degraded.flags.f_contiguous: raise ValueError('Degradation layout mismatch')
        if f==1: np.testing.assert_array_equal(degraded,profiles)
        w,r=map(np.asarray,predict(degraded))
        if w.shape!=(n,) or r.shape!=(n,) or not np.isfinite(w).all() or not np.isfinite(r).all() or (w<0).any() or ((r<0)|(r>1)).any(): raise ValueError('Invalid predictions')
        common=dict(Configuration=config_id(f,p),Factor=f,Phase=p)
        row=dict(**common,Simulated_Pixel_Size_um=f*3.96875,Profiles=n,**evaluate_resolution_predictions(refs,w,r,folds))
        rows=[]
        for k in range(1,5):
            mask=folds==k
            rows.append(dict(**common,Fold=k,Series=series[mask][0],Profiles=int(mask.sum()),**evaluate_resolution_predictions(refs[mask],w[mask],r[mask],folds[mask])))
        yield row,rows,w,r

def summarize(table):
    out=table.groupby('Factor').agg(Pixel_Size_um=('Simulated_Pixel_Size_um','first'),MAE_Mean=('MAE_um','mean'),MAE_Min=('MAE_um','min'),MAE_Max=('MAE_um','max'),RMSE_Mean=('RMSE_um','mean'),Failure_Mean=('Failure_Rate_pct','mean'),Failure_Min=('Failure_Rate_pct','min'),Failure_Max=('Failure_Rate_pct','max'),AUROC_Mean=('Macro_AUROC','mean'),AUROC_Min=('Macro_AUROC','min'),AUROC_Max=('Macro_AUROC','max'),AP_Mean=('Macro_AP','mean'),Configurations=('Configuration','size')).reset_index()
    baseline=out.loc[out.Factor==1,'MAE_Mean'].iloc[0]
    out['MAE_Ratio_vs_Baseline']=out.MAE_Mean/baseline if baseline else np.nan
    return out
