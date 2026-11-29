import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from experiments import GAMMAS, LAMBDAS, run_dataset, split_fixed_test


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


def test_smallest_dataset_end_to_end_fixed_test_nested_samples():
    rows = run_dataset("housing")
    assert [row["training_rows"] for row in rows] == [100, 250, 436]
    assert {row["test_rows"] for row in rows} == {109}
    for row in rows:
        assert row["usable_rows"] == 545
        assert row["model"] == "rbf_krr"
        assert row["lambda"] in LAMBDAS
        assert row["gamma"] in GAMMAS
        for metric in ("rmse", "mae", "linear_krr_rmse", "ridge_rmse"):
            assert np.isfinite(row[metric])
        for timing in ("kernel_construction_seconds", "fit_seconds", "tuning_seconds"):
            assert np.isfinite(row[timing]) and row[timing] >= 0
        assert row["linear_krr_ridge_max_abs_difference"] < 1e-6
