import numpy as np
import time
from scipy.linalg import cho_solve, cholesky
from sklearn.base import BaseEstimator, RegressorMixin


def linear_kernel(X, Y):
    return X @ Y.T


def rbf_kernel(X, Y, gamma):
    if gamma <= 0:
        raise ValueError("gamma must be positive")

    X_squared = np.sum(X * X, axis=1)[:, np.newaxis]
    Y_squared = np.sum(Y * Y, axis=1)[np.newaxis, :]
    squared_distances = X_squared + Y_squared - 2 * (X @ Y.T)
    return np.exp(-gamma * np.maximum(squared_distances, 0.0))


class KernelRidgeRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, lambda_=1.0, kernel="rbf", gamma=None):
        self.lambda_ = lambda_
        self.kernel = kernel
        self.gamma = gamma

    def _kernel_matrix(self, X, Y):
        if self.kernel == "linear":
            return linear_kernel(X, Y)
        if self.kernel == "rbf":
            if self.gamma is None:
                raise ValueError("gamma is required for the RBF kernel")
            return rbf_kernel(X, Y, self.gamma)
        raise ValueError(
            "kernel must be 'linear' or 'rbf'"
        )

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one value per row of X")
        if len(X) == 0:
            raise ValueError("X and y cannot be empty")
        if self.lambda_ <= 0:
            raise ValueError("lambda_ must be positive")

        self.X_train_ = X
        self.y_mean_ = float(np.mean(y))
        centered_y = y - self.y_mean_

        kernel_start = time.perf_counter()
        self.kernel_matrix_ = self._kernel_matrix(X, X)
        self.kernel_seconds_ = time.perf_counter() - kernel_start
        regularized_matrix = (
            self.kernel_matrix_
            + len(X) * self.lambda_ * np.eye(len(X))
        )
        fit_start = time.perf_counter()
        factor = cholesky(
            regularized_matrix,
            lower=True,
            check_finite=True
        )
        self.alpha_ = cho_solve(
            (factor, True),
            centered_y,
            check_finite=True
        )
        self.solve_seconds_ = time.perf_counter() - fit_start
        return self

    def predict(self, X):
        if not hasattr(self, "alpha_"):
            raise RuntimeError("The model must be fitted before prediction")

        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")

        cross_kernel = self._kernel_matrix(X, self.X_train_)
        return cross_kernel @ self.alpha_ + self.y_mean_
