# First end-to-end housing analysis

## Introduction

Kernel ridge regression (KRR) tests whether a similarity-based nonlinear model
can predict house prices more accurately than linear baselines. This first run
takes the smallest dataset from Kaggle download through held-out prediction.
The public project repository is [HousingPricePrediction](https://github.com/smaharjan-dev/HousingPricePrediction).

## Data and target

The Housing Prices dataset has 545 usable rows after removing rows with missing
or nonpositive targets and duplicate records. It describes individual homes
using area, room counts, amenities, and furnishing status. The target is the
`price` field in raw source units. The source CSV does not identify a currency,
so no currency conversion or currency label is assumed. Download source:
[Yasser H.'s Kaggle dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset).

We used a fixed random 80/20 split (seed 4330), yielding 436 training rows and
109 test rows. Each fit uses a nested prefix of one seeded permutation of those
436 training rows: 100, 250, then 436. The same 109 test homes are used at each
size. This dataset has no address or regional identifier, so the split tests
new homes from the same dataset, not transfer to a new geographic region.

## Preprocessing and model selection

Numeric missing values are imputed with the training-fold median and scaled.
Categorical missing values use the training-fold mode and are one-hot encoded.
After encoding, every predictor column, including each one-hot column, is
centered by its training-fold mean. KRR centers prices by the training-fold
mean and adds that mean back to predictions. Each validation fold fits its own
preprocessing. The held-out test set is not used to choose settings.

The RBF parameters were selected together on the same five shuffled folds:

- `lambda`: `[0.0001, 0.001, 0.01, 0.1, 1.0]`
- `gamma`: `[0.001, 0.01, 0.1, 1.0]`
- Selection metric: mean validation RMSE; 20 parameter pairs, 5 folds.

The selected `(lambda, gamma)` pairs for 100, 250, and 436 training rows were
`(0.001, 0.001)`, `(0.0001, 0.001)`, and `(0.001, 0.01)` respectively.

For the linear-kernel check, predictors and prices use the same training-mean
centering. At reference `lambda = 0.01`, ridge uses `alpha = n * lambda`, where
`n` is that fit's training row count. On the held-out homes, the largest
absolute prediction difference was `3.17e-8` raw price units (at `n = 436`).
This is numerical agreement between the two implementations.

## Held-out results and timing

| Training rows | Test rows | RBF RMSE | RBF MAE | Linear KRR / ridge RMSE | Linear KRR / ridge MAE | Kernel construction (s) | Solve (s) | Tuning (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 109 | 1,230,288 | 864,527 | 1,198,750 | 843,953 | 0.00019 | 0.00024 | 1.201 |
| 250 | 109 | 1,119,322 | 785,022 | 1,117,926 | 789,706 | 0.00708 | 0.05677 | 0.305 |
| 436 | 109 | 1,086,006 | 777,439 | 1,095,878 | 776,054 | 0.00235 | 0.10220 | 0.464 |

Kernel construction and solve times are from the final refit at each training
size. Tuning time is the wall-clock time for the full 5-fold, 20-pair grid
search, including the final refit; it therefore includes many kernel builds
and solves and is not an additive component of the single-refit columns.
Parallel scheduling and process startup affect these small timing values.

The RBF model was worse than the linear baseline at 100 rows. At 250 and 436
rows, it had slightly lower RMSE, while linear KRR had slightly lower MAE at
both sizes. These are small differences, so this split gives limited evidence
that the nonlinear kernel improves predictions. Increasing the training set
reduced RBF RMSE by about 12% and MAE by about 10% from 100 to 436 rows. These
results describe this dataset's individual-home asking price target only.
They should not be compared numerically with California's
census-block median values or U.S. listing prices, which represent different
targets and sampling processes.

## Validation rules for the other sources

The U.S. CSV calls its fields `status` and `prev_sold_date`. A current
`for_sale` status may be known at pricing time, but the column also includes
post-listing states such as `sold`, so it would condition predictions on a
later outcome. `prev_sold_date` refers to an earlier sale and could be known,
but the source does not establish its availability when each listing was
priced; both fields are excluded. Repeat listings are grouped by the source's
`street`, city, state, and ZIP key. The field is an identifier in this dataset,
not a street address.

For California, the planned held-out test is the full southern latitude band
(`latitude < 35.5`), with geographic blocks also kept intact across tuning
folds. This tests transfer to a distinct region instead of randomly splitting
nearby census blocks. Neither of these additional datasets is included in the
first-run metric table above.
