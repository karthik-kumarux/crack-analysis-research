"""Research implementation extracted from Notebook 06."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


# Notebook 06, cell 116
def evaluate_resolution_predictions(
    references,
    predictions,
    risk_scores,
    groups
):

    signed_errors = predictions - references

    absolute_errors = np.abs(
        signed_errors
    )

    failures = absolute_errors > 50

    auc_values = []
    ap_values = []

    for fold in np.unique(groups):

        mask = groups == fold

        fold_failures = failures[mask]

        if np.unique(fold_failures).size == 2:

            auc_values.append(
                roc_auc_score(
                    fold_failures,
                    risk_scores[mask]
                )
            )

            ap_values.append(
                average_precision_score(
                    fold_failures,
                    risk_scores[mask]
                )
            )

    return {
        "MAE_um": absolute_errors.mean(),

        "RMSE_um": np.sqrt(
            np.mean(signed_errors ** 2)
        ),

        "Bias_um": signed_errors.mean(),

        "P95_Absolute_Error_um":
            np.percentile(absolute_errors, 95),

        "Failure_Rate_pct":
            failures.mean() * 100,

        "Within_50um_pct":
            (~failures).mean() * 100,

        "Macro_AUROC":
            np.mean(auc_values)
            if auc_values else np.nan,

        "Macro_AP":
            np.mean(ap_values)
            if ap_values else np.nan,

        "Valid_AUC_Folds": len(auc_values)
    }
