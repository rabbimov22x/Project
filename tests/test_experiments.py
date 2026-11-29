import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from experiments import (GAMMAS, LAMBDAS, ScaledPenaltyRidge, run_dataset,
                         split_fixed_test)


def test_california_split_holds_out_whole_southern_latitude_band():
    frame = pd.DataFrame({"latitude": [32., 33., 34., 36., 38., 40.]})
    train, test = split_fixed_test(frame, "california")
    assert len(test) == 3
    assert np.all(frame.iloc[test].latitude < 35.5)
    assert np.all(frame.iloc[train].latitude >= 35.5)
    assert set(train).isdisjoint(test)


def test_usa_split_keeps_repeat_home_listings_together():
    homes = pd.DataFrame({
        "street": [1000 + i for i in range(10) for _ in range(2)],
        "city": ["Town"] * 20,
        "state": ["CA"] * 20,
        "zip_code": [90000 + i for i in range(10) for _ in range(2)],
    })
    train, test = split_fixed_test(homes, "usarealestate")
    key = homes[["street", "city", "state", "zip_code"]].astype(str).agg("|".join, axis=1)
    assert set(key.iloc[train]).isdisjoint(set(key.iloc[test]))
    assert len(test) % 2 == 0


def test_rbf_grid_searches_lambda_and_gamma_together():
    assert LAMBDAS == [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    assert GAMMAS == [1e-3, 1e-2, 1e-1, 1.0]


def test_ridge_scales_reference_penalty_by_each_fit_size_and_centers_target():
    X = np.array([[-1.], [0.], [1.]])
    y = np.array([10., 12., 16.])
    model = ScaledPenaltyRidge(lambda_=.2).fit(X, y)
    assert model.model_.alpha == len(X) * .2
    assert np.allclose(model.predict(X).mean(), y.mean())


def test_smallest_dataset_end_to_end_fixed_test_nested_samples():
    records = run_dataset("housing")
    assert [row["training_rows"] for row in records] == [100, 250, 436]
    assert {row["test_rows"] for row in records} == {109}
    for row in records:
        assert row["usable_rows"] == 545
        assert set(row["models"]) == {"ols", "ridge", "linear_krr", "rbf_krr"}
        assert row["models"]["rbf_krr"]["lambda"] in LAMBDAS
        assert row["models"]["rbf_krr"]["gamma"] in GAMMAS
        for model_result in row["models"].values():
            for metric in ("rmse", "mae"):
                assert np.isfinite(model_result[metric])
            for timing in ("kernel_construction_seconds", "fit_seconds", "tuning_seconds"):
                assert np.isfinite(model_result[timing]) and model_result[timing] >= 0
        assert row["linear_krr_ridge_max_abs_difference"] < 1e-6
