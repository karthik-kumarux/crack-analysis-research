"""Primary M3/R3 nested leave-one-series-out evaluation.

Orchestration adapted from Notebook 06 cells 35, 38 and 39.
Requires the full canonical feature matrix in original record order.
"""
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits
from .models import create_width_model, create_reliability_model


def run_nested(X, reference, series, *, progress=print):
    """Fit the primary models; return out-of-fold predictions and inner records.

    The inner records retain the original LOGO concatenation order. Outer
    labels are used only for evaluation, never for training the risk model.
    """
    X = np.asarray(X, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    series = np.asarray(series)
    n = len(X)
    if X.shape != (n, 107) or reference.shape != (n,) or series.shape != (n,):
        raise ValueError('Invalid input dimensions')
    if not np.isfinite(X).all() or not np.isfinite(reference).all():
        raise ValueError('Non-finite data')
    if len(np.unique(series)) != 4:
        raise ValueError('Expected four series')
    logo = LeaveOneGroupOut()
    widths = np.full(n, np.nan)
    risks = np.full(n, np.nan)
    folds = np.zeros(n, dtype=int)
    inner_records = []

    def fit_predict(train, val):
        if set(series[train]) & set(series[val]):
            raise RuntimeError('Series overlap')
        model = create_width_model()
        with threadpool_limits(limits=2):
            model.fit(X[train], reference[train])
            return np.maximum(model.predict(X[val]), 0)

    # First recover the original outer and inner width predictions.
    for fold, (dev, test) in enumerate(logo.split(X, groups=series), 1):
        for a, b in logo.split(X[dev], groups=series[dev]):
            train, val = dev[a], dev[b]
            pred = fit_predict(train, val)
            for idx, width in zip(val, pred):
                error = abs(width-reference[idx])
                inner_records.append((fold, int(idx), float(width), float(error), int(error > 50)))
        widths[test] = fit_predict(dev, test)
        folds[test] = fold
        progress(f'M3 fold {fold}: {series[test[0]]}')
    if not np.isfinite(widths).all():
        raise RuntimeError('Incomplete width prediction')

    # Then fit R3 on cross-fitted errors in each outer development set.
    for fold in range(1, 5):
        rows = [r for r in inner_records if r[0] == fold]
        idx = np.array([r[1] for r in rows], dtype=int)
        inner_width = np.array([r[2] for r in rows])
        y = np.array([r[4] for r in rows])
        test = np.flatnonzero(folds == fold)
        if len(np.unique(idx)) != len(idx) or len(idx)+len(test) != n or set(series[idx]) & set(series[test]):
            raise RuntimeError('Inner/outer split invalid')
        if len(np.unique(y)) != 2:
            raise ValueError('Inner training requires both failure classes')
        model = create_reliability_model()
        with threadpool_limits(limits=2):
            model.fit(np.column_stack([inner_width, X[idx]]), y)
            risks[test] = model.predict_proba(np.column_stack([widths[test], X[test]]))[:, 1]
        progress(f'R3 fold {fold}: {series[test[0]]}')
    if not np.isfinite(risks).all():
        raise RuntimeError('Incomplete risk prediction')
    return widths, risks, folds, inner_records
