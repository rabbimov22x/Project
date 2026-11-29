import numpy as np
from scipy.linalg import norm
from pathlib import Path
import sys
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge

PROJECT_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(PROJECT_SRC))

from kernel_ridge import (
    KernelRidgeRegressor,
    linear_kernel,
    rbf_kernel,
)


def test_linear_kernel_matches_dot_product():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    Y = np.array([[5.0, 6.0]])

    assert np.allclose(linear_kernel(X, Y), X @ Y.T)


def test_rbf_kernel_is_symmetric_and_includes_diagonal_one():
    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    K = rbf_kernel(X, X, gamma=0.5)

    assert np.allclose(K, K.T)
    assert np.allclose(np.diag(K), 1.0)


def test_linear_kernel_ridge_matches_sklearn():
    X = np.array(
        [[0.0], [1.0], [2.0], [3.0], [4.0]]
    )
    y = np.array([1.0, 3.0, 5.0, 7.0, 9.0])

    custom = KernelRidgeRegressor(
        lambda_=0.1,
        kernel="linear"
    ).fit(X, y)
    y_centered = y - np.mean(y)
    sklearn_model = KernelRidge(
        alpha=0.1 * len(X),
        kernel="linear"
    ).fit(X, y_centered)

    assert np.allclose(
        custom.predict(X),
        sklearn_model.predict(X) + np.mean(y),
        rtol=1e-6,
        atol=1e-6
    )


def test_fitted_model_satisfies_regularized_system():
    X = np.array(
        [[0.0], [1.0], [2.0], [3.0]]
    )
    y = np.array([2.0, 3.0, 5.0, 8.0])
    model = KernelRidgeRegressor(
        lambda_=0.2,
        kernel="rbf",
        gamma=0.5
    ).fit(X, y)

    residual = (
        (model.kernel_matrix_
         + len(X) * model.lambda_ * np.eye(len(X)))
        @ model.alpha_
        - (y - model.y_mean_)
    )

    assert norm(residual) < 1e-10


def test_linear_krr_matches_ridge_with_n_lambda_penalty():
    X = np.array([[1., 0., 2.], [0., 1., 1.], [1., 1., 0.], [0., 0., 3.]])
    X = X - X.mean(axis=0)  # includes a centered one-hot-like column
    y = np.array([100., 125., 160., 140.])
    y_mean = y.mean()
    lam = 0.03
    krr = KernelRidgeRegressor(lambda_=lam, kernel="linear").fit(X, y)
    ridge = Ridge(alpha=len(X) * lam, fit_intercept=False)
    ridge.fit(X, y - y_mean)
    assert np.allclose(krr.predict(X), ridge.predict(X) + y_mean, atol=1e-9)
