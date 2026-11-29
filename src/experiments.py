"""Nested-sample housing experiments with fixed held-out rows."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import (GridSearchCV, GroupKFold,
                                     GroupShuffleSplit, KFold, train_test_split)
from sklearn.pipeline import Pipeline

from kernel_ridge import KernelRidgeRegressor
from preprocessing import DATASETS, DATA_DIR, load_dataset, make_preprocessor

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
GAMMAS = [1e-3, 1e-2, 1e-1, 1.0]
REFERENCE_LAMBDA = 1e-2
MAX_TRAIN_ROWS = 1000
MAX_DATA_ROWS = 5000


class ScaledPenaltyRidge(BaseEstimator, RegressorMixin):
    """Primal ridge with alpha = n_fit * lambda and fold-local y centering."""
    def __init__(self, lambda_=1.0):
        self.lambda_ = lambda_

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.y_mean_ = float(y.mean())
        self.model_ = Ridge(alpha=len(y) * self.lambda_, fit_intercept=False)
        start = time.perf_counter()
        self.model_.fit(X, y - self.y_mean_)
        self.fit_seconds_ = time.perf_counter() - start
        return self

    def predict(self, X):
        return self.model_.predict(X) + self.y_mean_


def spatial_regions(frame):
    """Coarse spatial cells used as indivisible California CV groups."""
    lon = pd.qcut(frame.longitude, 4, labels=False, duplicates="drop")
    lat = pd.qcut(frame.latitude, 4, labels=False, duplicates="drop")
    return (lat.astype(str) + "_" + lon.astype(str)).to_numpy()


def home_groups(frame, columns):
    keys = frame[columns].astype("string").fillna("<missing>").agg("|".join, axis=1)
    return pd.factorize(keys)[0]


def split_fixed_test(frame, dataset_name):
    config = DATASETS[dataset_name]
    if config["split"] == "home_group":
        groups = home_groups(frame, config["group_columns"])
        splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=4330)
        train_idx, test_idx = next(splitter.split(frame, groups=groups))
        return train_idx, test_idx
    if config["split"] == "california_region":
        # The southern latitude band is absent from all training rows.
        mask = frame.latitude < 35.5
        test_idx = np.flatnonzero(mask.to_numpy())
        train_idx = np.flatnonzero((~mask).to_numpy())
        return train_idx, test_idx
    return train_test_split(np.arange(len(frame)), test_size=.2, random_state=4330)


def cv_for(dataset_name, X, training_frame):
    config = DATASETS[dataset_name]
    if config["split"] == "home_group":
        groups = home_groups(training_frame, config["group_columns"])
        splitter = GroupKFold(n_splits=5)
        return list(splitter.split(X, groups=groups))
    if config["split"] == "california_region":
        regions = spatial_regions(training_frame)
        splitter = GroupKFold(n_splits=5)
        return list(splitter.split(X, groups=regions))
    return list(KFold(n_splits=5, shuffle=True, random_state=4330).split(X))


def make_model_pipeline(frame, features, model):
    return Pipeline([
        ("preprocess", make_preprocessor(frame[features])),
        ("model", model),
    ])


def scores(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def fit_baselines(X_train, y_train, X_test, y_test, n):
    y_mean = float(np.mean(y_train))
    centered_y = y_train - y_mean
    model = LinearRegression(fit_intercept=False)
    start = time.perf_counter()
    model.fit(X_train, centered_y)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prediction = model.predict(X_test) + y_mean
    predict_seconds = time.perf_counter() - start
    results = {"ols": {**scores(y_test, prediction), "fit_seconds": fit_seconds,
                       "predict_seconds": predict_seconds,
                       "kernel_construction_seconds": 0.0, "tuning_seconds": 0.0,
                       "lambda": np.nan, "gamma": np.nan}}
    return results, {"ols": prediction}


def run_dataset(dataset_name):
    config = DATASETS[dataset_name]
    frame = load_dataset(dataset_name, max_records=MAX_DATA_ROWS)
    usable_source_rows = frame.attrs["usable_source_rows"]
    features, target = config["features"], config["target"]
    train_idx, test_idx = split_fixed_test(frame, dataset_name)
    train_frame, test_frame = frame.iloc[train_idx], frame.iloc[test_idx]

    # Keep the whole spatial test region for California; cap other test sets
    # to the 5,000-record experiment sample. Test rows stay fixed at all n.
    y_test = test_frame[target].to_numpy(dtype=float)
    X_test_frame = test_frame[features]
    X_test_raw = X_test_frame
    rng = np.random.default_rng(4330)
    train_order = rng.permutation(len(train_frame))
    max_n = min(MAX_TRAIN_ROWS, len(train_order))
    sizes = [n for n in (100, 250, 500, MAX_TRAIN_ROWS) if n < max_n]
    if max_n not in sizes:
        sizes.append(max_n)
    sizes = sorted(set(sizes))
    records = []

    for n in sizes:
        sample = train_frame.iloc[train_order[:n]]
        X_train_raw = sample[features]
        y_train = sample[target].to_numpy(dtype=float)
        cv_splits = cv_for(dataset_name, X_train_raw, sample)

        # Tune Ridge's lambda on these same folds, scaling alpha by each
        # fold's own training row count.
        ridge_search = GridSearchCV(
            make_model_pipeline(sample, features, ScaledPenaltyRidge()),
            {"model__lambda_": LAMBDAS},
            scoring="neg_root_mean_squared_error", cv=cv_splits,
            n_jobs=-1, refit=True,
        )
        start = time.perf_counter()
        ridge_search.fit(X_train_raw, y_train)
        ridge_tuning_seconds = time.perf_counter() - start
        ridge_best = ridge_search.best_estimator_
        ridge_lambda = float(ridge_best.named_steps["model"].lambda_)

        estimator = make_model_pipeline(
            sample, features, KernelRidgeRegressor(kernel="rbf"))
        search = GridSearchCV(
            estimator,
            {"model__lambda_": LAMBDAS, "model__gamma": GAMMAS},
            scoring="neg_root_mean_squared_error", cv=cv_splits,
            n_jobs=-1, refit=True,
        )
        start = time.perf_counter()
        search.fit(X_train_raw, y_train)
        tuning_seconds = time.perf_counter() - start
        best = search.best_estimator_
        rbf_model = best.named_steps["model"]
        start = time.perf_counter()
        rbf_prediction = best.predict(X_test_raw)
        rbf_predict_seconds = time.perf_counter() - start

        # Fit the shared final preprocessing once for OLS, ridge, and linear KRR.
        preprocess = make_preprocessor(X_train_raw)
        start = time.perf_counter()
        X_train = preprocess.fit_transform(X_train_raw)
        X_test = preprocess.transform(X_test_raw)
        preprocessing_seconds = time.perf_counter() - start
        baseline_results, predictions = fit_baselines(
            X_train, y_train, X_test, y_test, n)

        ridge_model = Ridge(alpha=n * ridge_lambda, fit_intercept=False)
        start = time.perf_counter()
        ridge_model.fit(X_train, y_train - np.mean(y_train))
        ridge_fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        ridge_prediction = ridge_model.predict(X_test) + np.mean(y_train)
        ridge_predict_seconds = time.perf_counter() - start
        predictions["ridge"] = ridge_prediction
        baseline_results["ridge"] = {
            **scores(y_test, ridge_prediction),
            "fit_seconds": ridge_fit_seconds,
            "predict_seconds": ridge_predict_seconds,
            "kernel_construction_seconds": 0.0,
            "tuning_seconds": ridge_tuning_seconds,
            "lambda": ridge_lambda, "gamma": np.nan,
        }

        linear_model = KernelRidgeRegressor(
            lambda_=ridge_lambda, kernel="linear")
        linear_model.fit(X_train, y_train)
        start = time.perf_counter()
        linear_prediction = linear_model.predict(X_test)
        linear_predict_seconds = time.perf_counter() - start
        predictions["linear_krr"] = linear_prediction
        baseline_results["linear_krr"] = {
            **scores(y_test, linear_prediction),
            "fit_seconds": linear_model.solve_seconds_,
            "predict_seconds": linear_predict_seconds,
            "kernel_construction_seconds": linear_model.kernel_seconds_,
            "tuning_seconds": ridge_tuning_seconds,
            "lambda": ridge_lambda, "gamma": np.nan,
        }
        # Independent held-out equivalence check at the stated reference penalty.
        reference_linear = KernelRidgeRegressor(
            lambda_=REFERENCE_LAMBDA, kernel="linear").fit(X_train, y_train)
        reference_ridge = Ridge(alpha=n * REFERENCE_LAMBDA, fit_intercept=False)
        reference_ridge.fit(X_train, y_train - np.mean(y_train))
        reference_ridge_prediction = reference_ridge.predict(X_test) + np.mean(y_train)
        diff = float(np.max(np.abs(
            reference_linear.predict(X_test) - reference_ridge_prediction)))

        predictions["rbf_krr"] = rbf_prediction
        baseline_results["rbf_krr"] = {
            **scores(y_test, rbf_prediction),
            "fit_seconds": rbf_model.solve_seconds_,
            "predict_seconds": rbf_predict_seconds,
            "kernel_construction_seconds": rbf_model.kernel_seconds_,
            "tuning_seconds": tuning_seconds,
            "lambda": rbf_model.lambda_, "gamma": rbf_model.gamma,
        }
        record = {
            "dataset": dataset_name, "usable_rows": usable_source_rows,
            "sampled_rows": len(frame), "training_rows": n,
            "test_rows": len(test_frame), "preprocessing_seconds": preprocessing_seconds,
            "linear_krr_ridge_max_abs_difference": diff,
            "models": baseline_results, "predictions": predictions,
            "y_test": y_test,
        }
        records.append(record)
        print(f"{dataset_name} n={n}: RBF {rbf_model.lambda_=}, {rbf_model.gamma=}; "
              f"RMSE={baseline_results['rbf_krr']['rmse']:.5g}, "
              f"MAE={baseline_results['rbf_krr']['mae']:.5g}; "
              f"linear/ridge max difference={diff:.3g}")
    return records


def records_to_frames(records):
    summary, predictions = [], []
    for record in records:
        for model_name, values in record["models"].items():
            summary.append({
                "dataset": record["dataset"], "usable_rows": record["usable_rows"],
                "sampled_rows": record["sampled_rows"],
                "training_rows": record["training_rows"],
                "test_rows": record["test_rows"], "model": model_name,
                **values, "preprocessing_seconds": record["preprocessing_seconds"],
                "linear_krr_ridge_max_abs_difference": record[
                    "linear_krr_ridge_max_abs_difference"],
            })
        if record["training_rows"] == max(r["training_rows"] for r in records
                                          if r["dataset"] == record["dataset"]):
            for i, actual in enumerate(record["y_test"]):
                for model_name, prediction in record["predictions"].items():
                    predictions.append({
                        "dataset": record["dataset"], "training_rows": record["training_rows"],
                        "model": model_name, "actual": actual,
                        "prediction": float(prediction[i]),
                    })
    return pd.DataFrame(summary), pd.DataFrame(predictions)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--all", action="store_true", help="run all three datasets")
    args = parser.parse_args()
    if args.all and args.dataset:
        parser.error("choose either --all or --dataset")
    selected = list(DATASETS) if args.all else [args.dataset or "housing"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for name in selected:
        records.extend(run_dataset(name))
    summary, predictions = records_to_frames(records)
    summary.to_csv(RESULTS_DIR / "model_results.csv", index=False)
    predictions.to_csv(RESULTS_DIR / "final_predictions.csv", index=False)
    for name in selected:
        summary.loc[summary.dataset == name].to_csv(
            RESULTS_DIR / f"{name}_analysis.csv", index=False)
        print(f"{name}: source={DATASETS[name]['source']}; "
              f"usable rows={summary.loc[summary.dataset == name, 'usable_rows'].iloc[0]:,}; "
              f"units={DATASETS[name]['price_units']}")


if __name__ == "__main__":
    main()
