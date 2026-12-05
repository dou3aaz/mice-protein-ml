"""Leakage-free regression baselines for the mice protein dataset.

Run from the repository root with: python regression.py
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from commun import RANDOM_SEED, get_groups, get_regression_features, load_data, make_preprocessor

TARGET = "DYRK1A_N"


def evaluate_regression(df, model=None):
    """Evaluate a model using mouse-level folds and return one row of metrics per fold."""
    # A missing target has no correct value to compare against, so it cannot be
    # used in supervised evaluation. We keep all rows with observed targets.
    df = df.loc[df[TARGET].notna()].copy()
    X = get_regression_features(df, TARGET)
    y = df[TARGET]
    groups = get_groups(df)
    cv = GroupKFold(n_splits=5)
    rows = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
        train_y = y.iloc[train_idx]
        if model is None:
            # The baseline is allowed to use only the training fold's average.
            predictions = np.full(len(test_idx), train_y.mean())
        else:
            model.fit(X.iloc[train_idx], train_y)
            predictions = model.predict(X.iloc[test_idx])

        actual = y.iloc[test_idx]
        rows.append(
            {
                "fold": fold,
                "rmse": np.sqrt(mean_squared_error(actual, predictions)),
                "mae": mean_absolute_error(actual, predictions),
                "r2": r2_score(actual, predictions),
            }
        )
    return rows


def summarize(rows):
    """Return mean and standard deviation for each regression metric."""
    return {
        metric: (np.mean([row[metric] for row in rows]), np.std([row[metric] for row in rows]))
        for metric in ("rmse", "mae", "r2")
    }


def print_results(name, rows):
    summary = summarize(rows)
    print(name)
    for metric, (mean, std) in summary.items():
        print(f"  {metric.upper():4s}: {mean:.4f} +/- {std:.4f}")


def main():
    np.random.seed(RANDOM_SEED)
    df = load_data()
    linear_model = Pipeline(
        [
            ("preprocess", make_preprocessor()),
            ("model", LinearRegression()),
        ]
    )
    print(f"Dataset: {df.shape[0]} rows, {get_regression_features(df).shape[1]} regression features")
    print_results("Training-mean baseline", evaluate_regression(df))
    print_results("Scikit-learn linear regression", evaluate_regression(df, linear_model))


if __name__ == "__main__":
    main()
