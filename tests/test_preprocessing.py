import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import preprocessing
from preprocessing import DATASETS, load_dataset, make_preprocessor


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("not-a-dataset")


def test_load_dataset_checks_required_columns(tmp_path, monkeypatch):
    pd.DataFrame({"price": [1], "area": [4]}).to_csv(tmp_path / "HousingPrices.csv", index=False)
    monkeypatch.setattr(preprocessing, "DATA_DIR", tmp_path)
    with pytest.raises(KeyError, match="missing columns"):
        load_dataset("housing")


def test_load_dataset_drops_bad_targets_and_duplicates(tmp_path, monkeypatch):
    row = {"price": 4, "area": 10, "bedrooms": 2, "bathrooms": 1,
           "stories": 1, "parking": 0, "mainroad": "yes", "guestroom": "no",
           "basement": "no", "hotwaterheating": "no", "airconditioning": "no",
           "prefarea": "no", "furnishingstatus": "unfurnished"}
    frame = pd.DataFrame([row, row, {**row, "price": 0}, {**row, "price": np.nan}])
    frame.to_csv(tmp_path / "HousingPrices.csv", index=False)
    monkeypatch.setattr(preprocessing, "DATA_DIR", tmp_path)
    loaded = load_dataset("housing")
    assert len(loaded) == 1
    assert loaded.iloc[0].price == 4


def test_preprocessor_centers_numeric_and_one_hot_columns():
    train = pd.DataFrame({"continuous": [1., 2., 8.], "category": ["a", "a", "b"]})
    transform = make_preprocessor(train)
    matrix = transform.fit_transform(train)
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix.mean(axis=0), 0, atol=1e-12)


def test_fold_preprocessing_uses_training_data_only():
    train = pd.DataFrame({"continuous": [0., 2., 4.], "category": ["a", "a", "b"]})
    test = pd.DataFrame({"continuous": [1000.], "category": ["unseen"]})
    transform = make_preprocessor(train).fit(train)
    train_encoded = transform.transform(train)
    test_encoded = transform.transform(test)
    assert np.allclose(train_encoded.mean(axis=0), 0, atol=1e-12)
    assert np.isfinite(test_encoded).all()
    # Unknown categories are ignored and do not change the fitted dimensions.
    assert test_encoded.shape[1] == train_encoded.shape[1]


def test_housing_source_metadata_and_usable_rows():
    housing = load_dataset("housing")
    assert len(housing) == 545
    assert "yasserh/housing-prices-dataset" in DATASETS["housing"]["source"]
    assert "does not specify currency" in DATASETS["housing"]["price_units"]


def test_usa_listing_outcome_fields_are_not_predictors():
    features = set(DATASETS["usarealestate"]["features"])
    assert "status" not in features
    assert "prev_sold_date" not in features
    assert set(DATASETS["usarealestate"]["group_columns"]) == {
        "street", "city", "state", "zip_code"
    }
