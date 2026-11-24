import sys
from pathlib import Path

import pytest

PROJECT_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(PROJECT_SRC))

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


def test_usa_real_estate_preprocessing_shapes():
    X_train, X_test, y_train, y_test = prepare_dataset(
        "usarealestate",
        sample_size=500,
    )

    assert X_train.shape[0] == y_train.shape[0]
    assert X_test.shape[0] == y_test.shape[0]
    assert X_train.shape[1] == X_test.shape[1]
