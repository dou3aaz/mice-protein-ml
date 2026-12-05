"""Compare scikit-learn and NumPy regression using identical mouse-level folds."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from commun import get_groups, get_regression_features, load_data, make_preprocessor
from from_scratch import NumpyLinearRegression


def evaluate_models(df):
    # A missing target cannot be scored, but missing protein predictors are
    # handled by the fold-specific preprocessing below.
    df = df.loc[df["DYRK1A_N"].notna()].copy()
    X = get_regression_features(df)
    y = df["DYRK1A_N"]
    groups = get_groups(df)
    cv = GroupKFold(n_splits=5)
    results = {"NumPy from scratch": [], "scikit-learn": []}

    for train_idx, test_idx in cv.split(X, y, groups):
        preprocessor = make_preprocessor()
        X_train = preprocessor.fit_transform(X.iloc[train_idx])
        X_test = preprocessor.transform(X.iloc[test_idx])

        models = {
            "NumPy from scratch": NumpyLinearRegression(),
            "scikit-learn": LinearRegression(),
        }
        for name, model in models.items():
            model.fit(X_train, y.iloc[train_idx])
            predictions = model.predict(X_test)
            actual = y.iloc[test_idx]
            results[name].append(
                {
                    "rmse": np.sqrt(mean_squared_error(actual, predictions)),
                    "mae": mean_absolute_error(actual, predictions),
                    "r2": r2_score(actual, predictions),
                }
            )
    return results


def main():
    results = evaluate_models(load_data())
    for name, folds in results.items():
        print(name)
        for metric in ("rmse", "mae", "r2"):
            values = [fold[metric] for fold in folds]
            print(f"  {metric.upper():4s}: {np.mean(values):.4f} +/- {np.std(values):.4f}")


if __name__ == "__main__":
    main()
