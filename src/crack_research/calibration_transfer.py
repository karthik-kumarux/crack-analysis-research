"""Calibration-transfer orchestration adapted from Notebook 06 cells 50–52."""
from itertools import permutations
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits
from .models import create_width_model, create_reliability_model
from .calibration import calibrate_threshold


def run_calibration_transfer(X, reference, series, *, progress=print):
    """Run the 12 ordered test/calibration rotations; no external guarantee."""
    X_width = np.asarray(X, dtype=np.float64)
    y_width = np.asarray(reference, dtype=np.float64)
    series_groups = np.asarray(series)
    n = len(X_width)
    if X_width.shape != (n, 107) or y_width.shape != (n,) or series_groups.shape != (n,):
        raise ValueError("Invalid input dimensions")
    if not np.isfinite(X_width).all() or not np.isfinite(y_width).all():
        raise ValueError("Non-finite input")
    if pd.isna(series_groups).any() or len(np.unique(series_groups)) != 4:
        raise ValueError("Expected four nonmissing series")
    logo = LeaveOneGroupOut()

    def fit_predict(train_idx, pred_idx):
        if set(series_groups[train_idx]) & set(series_groups[pred_idx]):
            raise RuntimeError("Series overlap")
        model = create_width_model()
        with threadpool_limits(limits=2):
            model.fit(X_width[train_idx], y_width[train_idx])
            prediction = model.predict(X_width[pred_idx])
        return np.maximum(prediction, 0)

    unique_series = np.unique(series_groups)

    policy_records = []

    for test_series, cal_series in permutations(unique_series, 2):

        train_idx = np.flatnonzero(
            (series_groups != test_series) &
            (series_groups != cal_series)
        )

        cal_idx = np.flatnonzero(
            series_groups == cal_series
        )

        test_idx = np.flatnonzero(
            series_groups == test_series
        )

        # Cross-fitted width predictions within training series
        train_predictions = np.full(len(train_idx), np.nan)

        for a, b in logo.split(
            X_width[train_idx],
            groups=series_groups[train_idx]
        ):
            train_predictions[b] = fit_predict(
                train_idx[a],
                train_idx[b]
            )

        assert np.isfinite(train_predictions).all()

        X_train = np.column_stack([
            train_predictions,
            X_width[train_idx]
        ])

        y_train = (
            np.abs(
                train_predictions - y_width[train_idx]
            ) > 50
        ).astype(int)

        width_model = create_width_model()
        reliability_model = create_reliability_model()

        with threadpool_limits(limits=2):

            width_model.fit(
                X_width[train_idx],
                y_width[train_idx]
            )

            reliability_model.fit(X_train, y_train)

            def predict(indices):

                widths = np.maximum(
                    width_model.predict(X_width[indices]), 0
                )

                inputs = np.column_stack([
                    widths,
                    X_width[indices]
                ])

                scores = reliability_model.predict_proba(
                    inputs
                )[:, 1]

                errors = np.abs(widths - y_width[indices])

                return scores, errors

            cal_scores, cal_errors = predict(cal_idx)
            test_scores, test_errors = predict(test_idx)

        threshold = calibrate_threshold(
            cal_scores, cal_errors
        )

        cal_accept = cal_scores <= threshold
        test_accept = test_scores <= threshold

        policy_records.append({
            "Test_Series": test_series,
            "Calibration_Series": cal_series,
            "Threshold": threshold,
            "Calibration_Coverage_pct":
                cal_accept.mean() * 100,
            "Calibration_Failure_pct":
                (cal_errors[cal_accept] > 50).mean() * 100
                if cal_accept.any() else np.nan,
            "Test_Coverage_pct":
                test_accept.mean() * 100,
            "Test_Accepted": int(test_accept.sum()),
            "Test_Total": len(test_idx),
            "Test_Failure_pct":
                (test_errors[test_accept] > 50).mean() * 100
                if test_accept.any() else np.nan,
            "Test_Accepted_MAE_um":
                test_errors[test_accept].mean()
                if test_accept.any() else np.nan,
            "Unfiltered_MAE_um": test_errors.mean(),
            "Unfiltered_Failure_pct":
                (test_errors > 50).mean() * 100
        })

        progress(f"Test: {test_series} | Calibration: {cal_series} | Coverage: {test_accept.mean() * 100:.2f}")

    policy_results = pd.DataFrame(policy_records)

    assert len(policy_results) == 12

    return policy_results

def summarize_calibration(policy_results):
    policy_summary = policy_results.groupby(
        "Test_Series"
    ).agg(
        Rotations=("Threshold", "size"),
        Mean_Coverage_pct=("Test_Coverage_pct", "mean"),
        Mean_Failure_pct=("Test_Failure_pct", "mean"),
        Worst_Failure_pct=("Test_Failure_pct", "max"),
        Mean_Accepted_MAE=("Test_Accepted_MAE_um", "mean"),
        Valid_Acceptance_Runs=("Test_Failure_pct", "count")
    )
    return policy_summary
