# Results and analysis

## Overview

The experiments compare ordinary least squares (OLS), ridge regression,
linear-kernel KRR, and RBF KRR. Each dataset has its own fixed test rows and
nested training samples. All metrics are reported in that dataset's target
units; the datasets describe different markets and observation types, so their
error magnitudes should not be compared across datasets.

The experiment sample is capped at 5,000 records for computational control.
The housing file has 545 usable records, so all of them are used. Training
sizes are 100, 250, and 436 for Housing, and 100, 250, 500, and 1,000 for the
other two datasets. At every size, models use the same held-out rows.

## Data and split design

| Dataset | Source and target | Usable source rows | Experiment sample | Fixed test rows | Split design |
| --- | --- | ---: | ---: | ---: | --- |
| Housing Prices | [Kaggle: Yasser H.](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset); individual home `price`, raw source units (currency unspecified) | 545 | 545 | 109 | Seeded random 80/20 split |
| California Housing | [Kaggle: California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices); census-block `median_house_value`, USD | 20,640 | 5,000 | 2,799 | Southern region (latitude < 35.5) held out; none of its sampled rows enter training |
| USA Real Estate | [Kaggle: USA Real Estate](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset); listing `price`, USD | 2,224,561 | 5,000 | 1,000 | GroupShuffleSplit by source street ID, city, state, and ZIP; repeat home keys stay together |

The USA source's `status` includes later states such as `sold`, so it is not a
valid feature when setting a new listing price. Its `prev_sold_date` may be
known, but source documentation does not establish that it is available at the
prediction time; both columns are excluded. The numeric `street` field is
treated as a source home identifier and combined with city, state, and ZIP for
grouping.

## Preprocessing, tuning, and timing

Numeric missing values are filled with training-fold medians and standardized.
Categorical missing values use training-fold modes and one-hot encoding. A
final training-fold centering step centers every transformed predictor,
including one-hot columns. KRR centers prices by the training-fold mean and
adds that mean back to predictions. Ridge CV estimates a fold-specific
intercept, equivalent to centering that fold's prices. The held-out test set
does not influence preprocessing or model selection.

Ridge and RBF KRR use the same five folds at each sample size. For California,
folds keep spatial cells together. For USA listings, folds keep home groups
together. Housing uses shuffled KFold with seed 4330. Ridge searches
`lambda = [0.0001, 0.001, 0.01, 0.1, 1.0]`, with `alpha = n * lambda`. RBF KRR
searches that same lambda grid jointly with
`gamma = [0.001, 0.01, 0.1, 1.0]` (20 pairs). Both searches select by mean
validation RMSE. OLS has no tuning parameter. Linear KRR uses the lambda chosen
by ridge CV; at that penalty the two methods are mathematically equivalent.

As an independent implementation check, linear KRR and primal ridge were also
fit at reference `lambda = 0.01`, using `alpha = n * lambda`. The largest
absolute held-out prediction difference over every dataset and sample size was
`9.32e-7` target units (USA listings, 1,000 training rows).

Kernel construction, final solver fit, prediction, preprocessing, and grid
search wall time are recorded in `model_results.csv`. Grid-search wall time
includes fold preprocessing, all candidate fits, and the final refit. Final
kernel-build and solver-fit timings describe the selected full-training refit
separately; they are not additive to tuning time. Timing charts use a log axis
where model runtimes differ substantially.

## Held-out errors at the largest training size

| Dataset | Training rows | Model | RMSE | MAE | Selected setting |
| --- | ---: | --- | ---: | ---: | --- |
| Housing | 436 | OLS | 1,094,197 | 776,929 | — |
| Housing | 436 | Ridge | 1,095,878 | 776,054 | lambda = 0.01 |
| Housing | 436 | Linear KRR | 1,095,878 | 776,054 | lambda = 0.01 |
| Housing | 436 | RBF KRR | 1,086,006 | 777,439 | lambda = 0.001, gamma = 0.01 |
| California | 1,000 | OLS | 85,590 | 59,157 | — |
| California | 1,000 | Ridge | 84,788 | 58,229 | lambda = 0.01 |
| California | 1,000 | Linear KRR | 84,788 | 58,229 | lambda = 0.01 |
| California | 1,000 | RBF KRR | 140,439 | 118,135 | lambda = 0.0001, gamma = 0.01 |
| USA Real Estate | 1,000 | OLS | 1,059,967 | 468,582 | — |
| USA Real Estate | 1,000 | Ridge | 987,143 | 400,209 | lambda = 1.0 |
| USA Real Estate | 1,000 | Linear KRR | 987,143 | 400,209 | lambda = 1.0 |
| USA Real Estate | 1,000 | RBF KRR | 1,062,052 | 304,638 | lambda = 0.01, gamma = 0.1 |

Ridge and linear KRR have the same displayed errors because they use the same
selected penalty; the small numerical difference is below the shown precision.
Full metrics at every nested sample size are in `model_results.csv`.

## Timing at the largest training size

| Dataset | Model | Kernel build (s) | Solver fit (s) | Tuning (s) |
| --- | --- | ---: | ---: | ---: |
| Housing | OLS | 0.000000 | 0.000433 | 0.000000 |
| Housing | Ridge | 0.000000 | 0.000426 | 0.131803 |
| Housing | Linear KRR | 0.016974 | 0.072416 | 0.131803 |
| Housing | RBF KRR | 0.011997 | 0.082081 | 0.423633 |
| California | OLS | 0.000000 | 0.001925 | 0.000000 |
| California | Ridge | 0.000000 | 0.000642 | 0.156716 |
| California | Linear KRR | 0.005629 | 0.238425 | 0.156716 |
| California | RBF KRR | 0.010182 | 0.083922 | 0.664443 |
| USA Real Estate | OLS | 0.000000 | 0.018002 | 0.000000 |
| USA Real Estate | Ridge | 0.000000 | 0.002781 | 0.116982 |
| USA Real Estate | Linear KRR | 0.007942 | 0.107286 | 0.116982 |
| USA Real Estate | RBF KRR | 0.011242 | 0.103652 | 0.768239 |

Preprocessing time at the largest fit was 0.007812 s for Housing, 0.028344 s
for California, and 0.020053 s for USA Real Estate. Ridge and linear KRR share
the same CV-selected lambda, so the tuning time shown for both is the one shared
ridge lambda search, not two separate searches.

### Chosen RBF settings by training size

| Dataset | Training rows | lambda | gamma | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Housing | 100 | 0.001 | 0.001 | 1,230,288 | 864,527 |
| Housing | 250 | 0.0001 | 0.001 | 1,119,322 | 785,022 |
| Housing | 436 | 0.001 | 0.01 | 1,086,006 | 777,439 |
| California | 100 | 0.001 | 0.01 | 98,530 | 70,733 |
| California | 250 | 0.0001 | 0.01 | 126,339 | 104,873 |
| California | 500 | 0.0001 | 0.01 | 142,081 | 121,007 |
| California | 1,000 | 0.0001 | 0.01 | 140,439 | 118,135 |
| USA Real Estate | 100 | 0.0001 | 0.001 | 1,061,766 | 505,764 |
| USA Real Estate | 250 | 0.0001 | 0.001 | 1,014,475 | 374,122 |
| USA Real Estate | 500 | 0.0001 | 0.001 | 971,148 | 368,742 |
| USA Real Estate | 1,000 | 0.01 | 0.1 | 1,062,052 | 304,638 |

## Interpretation

On Housing, RBF has the lowest RMSE at 436 rows, but its MAE is slightly above
the linear models. At 100 rows the linear models do better on both metrics.
The nonlinear gains are modest and depend on sample size and metric.

California is the clearest failure for RBF in this design. The test set is an
unseen southern region, so the model must extrapolate geographically. Ridge
outperforms RBF substantially at every sample size. The selected gamma stays
at 0.01 and lambda reaches the low end of its grid at the larger samples,
suggesting the current search range does not remove the regional transfer
problem. This result supports using spatial holdouts when making claims about
new areas.

For USA listings, RBF at 1,000 rows has lower MAE than ridge but higher RMSE.
This points to improved typical errors alongside some larger misses. The
sampled test homes are separate from training home keys, but the 5,000-row
experiment sample limits conclusions about the full national listings
population.

These results show that a nonlinear kernel is useful when local similarity
patterns transfer to held-out homes, but it does not guarantee better
predictions under geographic or distribution shift. Exact KRR remains
computationally practical at the tested sizes; its quadratic kernel storage
and cubic solve cost make larger samples expensive. Possible improvements
include broader or data-scaled gamma grids, more spatially aware features,
larger group-aware samples, and approximate kernel methods.

## Figures

Each figure set uses the revised test and fold design. Prediction and residual
plots use the largest training fit for each dataset. Figures are also shown
in the [static results site](site/index.html).

### Housing

![Housing held-out metrics](housing/metrics.png)

![Housing runtime](housing/runtime.png)

![Housing predictions](housing/predictions.png)

![Housing residuals](housing/residuals.png)

### California

![California held-out metrics](california/metrics.png)

![California runtime](california/runtime.png)

![California predictions](california/predictions.png)

![California residuals](california/residuals.png)

### USA Real Estate

![USA Real Estate held-out metrics](usarealestate/metrics.png)

![USA Real Estate runtime](usarealestate/runtime.png)

![USA Real Estate predictions](usarealestate/predictions.png)

![USA Real Estate residuals](usarealestate/residuals.png)
