"""Dataset definitions and fold-local preprocessing for the experiments."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

DATASETS = {
    "housing": {
        "file": "HousingPrices.csv",
        "target": "price",
        "features": ["area", "bedrooms", "bathrooms", "stories", "parking",
                     "mainroad", "guestroom", "basement", "hotwaterheating",
                     "airconditioning", "prefarea", "furnishingstatus"],
        "split": "random",
        "source": "https://www.kaggle.com/datasets/yasserh/housing-prices-dataset",
        "price_units": "raw price units as supplied; source file does not specify currency",
    },
    "california": {
        "file": "CaliforniaHousingPrices.csv",
        "target": "median_house_value",
        "features": ["longitude", "latitude", "housing_median_age", "total_rooms",
                     "total_bedrooms", "population", "households", "median_income",
                     "ocean_proximity"],
        "split": "california_region",
        "source": "https://www.kaggle.com/datasets/camnugent/california-housing-prices",
        "price_units": "US dollars per census block median house value",
    },
    "usarealestate": {
        "file": "USARealEstate.csv",
        "target": "price",
        # Current status and previous sale date are excluded because the
        # timing/availability of these fields is ambiguous for this task.
        "features": ["bed", "bath", "acre_lot", "house_size", "state"],
        "split": "home_group",
        "group_columns": ["street", "city", "state", "zip_code"],
        "source": "https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset",
        "price_units": "US dollars (listing prices)",
    },
}


def load_dataset(dataset_name, max_records=5000):
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_name}'")
    config = DATASETS[dataset_name]
    path = DATA_DIR / config["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    required = set(config["features"] + [config["target"]]
                   + config.get("group_columns", []))
    columns = pd.read_csv(path, nrows=0).columns
    missing = sorted(required.difference(columns))
    if missing:
        raise KeyError(f"{config['file']} is missing columns: {', '.join(missing)}")
    frame = pd.read_csv(path, usecols=lambda column: column in required)
    frame = frame.dropna(subset=[config["target"]])
    frame = frame.loc[frame[config["target"]] > 0]
    usable_source_rows = len(frame)
    if max_records is not None and len(frame) > max_records:
        frame = frame.sample(n=max_records, random_state=4330)
    frame = frame.drop_duplicates().reset_index(drop=True)
    frame.attrs["usable_source_rows"] = usable_source_rows
    return frame


def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    # Numeric scaling and one-hot encoding are learned within each training
    # fold. The final scaler centers every resulting column, including dummies.
    pieces = []
    if numeric:
        pieces.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        pieces.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    return Pipeline([
        ("columns", ColumnTransformer(pieces, remainder="drop")),
        ("center", StandardScaler(with_mean=True, with_std=False)),
    ])
