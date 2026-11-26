"""Stratified cluster bootstrap of fixed predictions (Notebook 06, cells 104–105)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

METRICS = ('MAE_um', 'Failure_Rate_pct', 'R3_AUROC')
OVERALL = ('Pooled_MAE_um', 'Pooled_Failure_Rate_pct', 'Macro_R3_AUROC')


def calculate_metrics(errors, failures, scores):
    auc = roc_auc_score(failures, scores) if np.unique(failures).size == 2 else np.nan
    return np.array([errors.mean(), 100 * failures.mean(), auc])


def cluster_bootstrap(data, unit, iterations=1000, seed=42, progress=print):
    """Retain original series weights and draw order; never refit models."""
    if unit not in ('location', 'image') or not isinstance(iterations, int) or iterations < 1:
        raise ValueError('Invalid cluster unit or iteration count')
    required = ['Series','Image','Gridline','Stage','MANwidth','M3_width','R3_Ordinary']
    if data[required].isna().any().any() or data.duplicated(['Series','Image','Gridline','Stage']).any():
        raise ValueError('Missing values or duplicate stage records')
    if not np.isfinite(data[['MANwidth','M3_width','R3_Ordinary']].to_numpy(float)).all():
        raise ValueError('Non-finite predictions or reference widths')
    if not data.groupby(['Series','Image','Gridline']).Stage.agg(lambda x: set(x)==set(range(1,7))).all():
        raise ValueError('Every location must retain all six stages')
    if data.Series.nunique()!=4:
        raise ValueError('Expected four series')
    rng = np.random.default_rng(seed)
    names, sizes, points, draws = [], [], [], []
    for series, subset in data.groupby('Series', sort=True):
        subset = subset.reset_index(drop=True)
        errors = np.abs(subset.M3_width.to_numpy() - subset.MANwidth.to_numpy())
        failures = (errors > 50).astype(int)
        scores = subset.R3_Ordinary.to_numpy()
        if unit == 'location':
            clusters = np.stack(list(subset.groupby(['Image','Gridline']).indices.values()))
        else:
            clusters = list(subset.groupby('Image').indices.values())
        n = len(clusters)
        sample = np.full((iterations,3), np.nan)
        for b in range(iterations):
            chosen = rng.integers(0,n,size=n)
            idx = clusters[chosen].ravel() if unit=='location' else np.concatenate([clusters[i] for i in chosen])
            sample[b] = calculate_metrics(errors[idx],failures[idx],scores[idx])
        names.append(series); sizes.append(len(subset)); points.append(calculate_metrics(errors,failures,scores)); draws.append(sample)
        progress(f'{unit}: {series} | clusters={n} | complete')
    draws = np.stack(draws); points = np.stack(points)
    weights = np.asarray(sizes,dtype=float); weights /= weights.sum()
    overall_draws = np.column_stack([np.average(draws[:,:,0],axis=0,weights=weights),np.average(draws[:,:,1],axis=0,weights=weights),draws[:,:,2].mean(axis=0)])
    overall_points = [np.average(points[:,0],weights=weights),np.average(points[:,1],weights=weights),points[:,2].mean()]
    records=[]
    for scope, metrics, estimate, values in [(s,METRICS,p,d) for s,p,d in zip(names,points,draws)]+[('Overall',OVERALL,overall_points,overall_draws)]:
        for j,metric in enumerate(metrics):
            valid=values[:,j][np.isfinite(values[:,j])]
            records.append(dict(Scope=scope,Metric=metric,Estimate=float(estimate[j]),Bootstrap_P2_5=float(np.percentile(valid,2.5)) if len(valid) else np.nan,Bootstrap_P97_5=float(np.percentile(valid,97.5)) if len(valid) else np.nan,Valid_Replicates=len(valid)))
    return pd.DataFrame(records), np.asarray(names), draws, weights, overall_draws
