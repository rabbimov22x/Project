# HousingPricePrediction

Kernel ridge regression experiments for housing-price prediction.

## Setup

Create a virtual environment and install the project dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Download datasets

Download the smallest dataset used for the first end-to-end run:

```bash
.venv/bin/python src/download_data.py housing
```

Download the USA real-estate listing dataset with:

```bash
.venv/bin/python src/download_data.py usarealestate
```

The California housing CSV is included in `data/CaliforniaHousingPrices.csv`.

## Run the model experiments

Run the first dataset:

```bash
.venv/bin/python src/experiments.py
```

The default runs the 545-row Housing Prices dataset through preprocessing,
cross-validation, and held-out prediction. Select another configured dataset
explicitly with `--dataset california` or `--dataset usarealestate` (download
the USA CSV first).

Run all three datasets with the revised split design:

```bash
.venv/bin/python src/experiments.py --all
.venv/bin/python src/plot_results.py
.venv/bin/python src/build_results_site.py
```

## Dataset status

- `data/HousingPrices.csv` is downloaded from
  [Yasser H.'s Kaggle Housing Prices dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)
  and contains 545 rows. The source CSV does not specify currency.
- `data/CaliforniaHousingPrices.csv` is downloaded from
  [California Housing Prices on Kaggle](https://www.kaggle.com/datasets/camnugent/california-housing-prices).
- `data/USARealEstate.csv` is downloaded from
  `ahmedshahriarsakib/usa-real-estate-dataset` (Kaggle, version 25) and contains
  2,226,382 rows.

The final analysis, including split design, tuning grids, metrics, timings, and
interpretation, is in [`results/analysis.md`](results/analysis.md). Complete
metrics are in [`results/model_results.csv`](results/model_results.csv), and
held-out predictions are in `results/final_predictions.csv`. Each dataset
folder contains current metric, runtime, prediction, and residual graphs.
The figures are embedded below; open [`results/site/index.html`](results/site/index.html)
for the static gallery.

### Housing Prices

![Housing metric comparison](results/housing/metrics.png)

[Runtime](results/housing/runtime.png) · [Predictions](results/housing/predictions.png) · [Residuals](results/housing/residuals.png)

### California Housing

![California metric comparison](results/california/metrics.png)

[Runtime](results/california/runtime.png) · [Predictions](results/california/predictions.png) · [Residuals](results/california/residuals.png)

### USA Real Estate listings

![USA Real Estate metric comparison](results/usarealestate/metrics.png)

[Runtime](results/usarealestate/runtime.png) · [Predictions](results/usarealestate/predictions.png) · [Residuals](results/usarealestate/residuals.png)
