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

Download the smallest dataset used for the first end-to-end run:

```bash
.venv/bin/python src/download_data.py housing
```

## Run the model experiments

```bash
.venv/bin/python src/experiments.py
```

The default runs the 545-row Housing Prices dataset from download through
prediction. Select another configured dataset explicitly with
`--dataset california` or `--dataset usarealestate`.

## Dataset status

- `data/HousingPrices.csv` is downloaded from
  [Yasser H.'s Kaggle Housing Prices dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)
  and contains 545 rows. The source CSV does not specify currency.
- `data/CaliforniaHousingPrices.csv` is downloaded from
  [California Housing Prices on Kaggle](https://www.kaggle.com/datasets/camnugent/california-housing-prices).
- `data/USARealEstate.csv` is downloaded from
  `ahmedshahriarsakib/usa-real-estate-dataset` (Kaggle, version 25) and contains
  2,226,382 rows.

The current first-dataset analysis, including the tuning grid, split rules,
metrics, and timings, is documented in [`results/analysis.md`](results/analysis.md).
Machine-readable metrics are written to `results/housing_analysis.csv`.
