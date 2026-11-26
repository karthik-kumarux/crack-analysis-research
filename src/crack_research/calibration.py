"""Research implementation extracted from Notebook 06."""

import numpy as np


# Notebook 06, cell 50
TARGET_RISK = 0.05


# Notebook 06, cell 50
MIN_COVERAGE = 0.20


# Notebook 06, cell 50
def calibrate_threshold(scores, errors):

    scores = np.asarray(scores)
    failures = np.asarray(errors) > 50

    order = np.argsort(scores, kind="stable")

    sorted_scores = scores[order]
    sorted_failures = failures[order]

    n = len(scores)

    accepted = np.arange(1, n + 1)

    risk = np.cumsum(sorted_failures) / accepted
    coverage = accepted / n

    # Only evaluate complete groups of tied scores
    boundaries = np.r_[
        sorted_scores[:-1] != sorted_scores[1:],
        True
    ]

    eligible = np.flatnonzero(
        (risk <= TARGET_RISK) &
        (coverage >= MIN_COVERAGE) &
        boundaries
    )

    if len(eligible) == 0:
        return -1.0

    return float(sorted_scores[eligible[-1]])
