# HousingPricePrediction

Kernel ridge regression experiments for housing-price prediction.

## Setup

Create a virtual environment and install the project dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run preprocessing

```bash
.venv/bin/python src/preprocessing.py
```

## Download the USA dataset

The USA CSV can be downloaded again with:

```bash
.venv/bin/python src/download_data.py
```

## Run the model experiments

```bash
.venv/bin/python src/experiments.py
```

This runs all configured datasets whose CSV files are present in `data/`.

## Dataset status

- `data/HousingPrices.csv` is present and is tested successfully.
- `data/CaliforniaHousingPrices.csv` is present and is tested successfully.
- `data/USARealEstate.csv` is present. It is downloaded from
  `ahmedshahriarsakib/usa-real-estate-dataset` (Kaggle, version 25) and contains
  2,226,382 rows.

Experiment metrics and plots are written to `results/`.
