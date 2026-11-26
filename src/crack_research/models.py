"""Research implementation extracted from Notebook 06."""

from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier


# Notebook 06, cell 35
def create_width_model():

    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.08,
        max_iter=120,
        max_leaf_nodes=31,
        max_bins=64,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )


# Notebook 06, cell 39
def create_reliability_model():

    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )
