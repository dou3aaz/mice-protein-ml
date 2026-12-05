"""A small NumPy-only linear regression model.

This is intentionally written out so the mathematics is visible. Scikit-learn
is still used for imputation and scaling in the comparison script.
"""

import numpy as np


class NumpyLinearRegression:
    """Linear regression solved with the ordinary least-squares equation."""

    def __init__(self):
        self.weights = None

    def fit(self, X, y):
        """Learn weights using beta = (X^T X)^-1 X^T y.

        lstsq is the numerically safer NumPy implementation of the same
        least-squares solution and also works when columns are correlated.
        """
        X_with_intercept = np.column_stack([np.ones(len(X)), X])
        self.weights = np.linalg.lstsq(X_with_intercept, np.asarray(y), rcond=None)[0]
        return self

    def predict(self, X):
        """Return predictions for rows that have already been preprocessed."""
        if self.weights is None:
            raise RuntimeError("Call fit before predict.")
        X_with_intercept = np.column_stack([np.ones(len(X)), X])
        return X_with_intercept @ self.weights
