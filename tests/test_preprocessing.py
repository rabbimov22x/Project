import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(PROJECT_SRC))

import preprocessing
from preprocessing import prepare_dataset


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="Unknown dataset"):
        prepare_dataset("not-a-dataset")


def test_invalid_sample_size_is_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        prepare_dataset("housing", sample_size=0)


def test_housing_preprocessing_shapes():
    X_train, X_test, y_train, y_test = prepare_dataset(
        "housing",
        sample_size=500,
    )

    assert X_train.shape[0] == y_train.shape[0]
    assert X_test.shape[0] == y_test.shape[0]
    assert X_train.shape[1] == X_test.shape[1]


def test_usa_real_estate_preprocessing_shapes(tmp_path, monkeypatch):
    rows = pd.DataFrame({
        "price": [250000, 275000, 300000, 325000, 350000, 375000, 400000, 425000],
        "bed": [2, 3, 3, 4, 2, 3, 4, 5],
        "bath": [1, 2, 2, 3, 1, 2, 3, 4],
        "acre_lot": [0.1, 0.2, 0.15, 0.3, 0.1, 0.25, 0.35, 0.4],
        "house_size": [1000, 1200, 1400, 1600, 1100, 1300, 1700, 1900],
        "status": ["for_sale", "sold"] * 4,
        "state": ["CA", "NY", "CA", "NY", "TX", "TX", "CA", "NY"],
    })
    rows.to_csv(tmp_path / "USARealEstate.csv", index=False)
    monkeypatch.setattr(preprocessing, "DATA_DIR", tmp_path)

    X_train, X_test, y_train, y_test = prepare_dataset(
        "usarealestate",
        sample_size=8,
    )

    assert X_train.shape[0] == y_train.shape[0]
    assert X_test.shape[0] == y_test.shape[0]
    assert X_train.shape[1] == X_test.shape[1]
