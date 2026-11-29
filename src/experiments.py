"""Fixed-test nested-sample KRR experiments with fold-local preprocessing."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold,
                                     GroupShuffleSplit, train_test_split)
from sklearn.pipeline import Pipeline

from preprocessing import DATASETS, DATA_DIR, load_dataset, make_preprocessor
from kernel_ridge import KernelRidgeRegressor

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
GAMMAS = [1e-3, 1e-2, 1e-1, 1.0]
REFERENCE_LAMBDA = 1e-2


def spatial_regions(frame):
    """Coarse geographic blocks used to keep California CV folds regional."""
    lon = pd.qcut(frame.longitude, 4, labels=False, duplicates="drop")
    lat = pd.qcut(frame.latitude, 4, labels=False, duplicates="drop")
    return (lat.astype(str) + "_" + lon.astype(str)).to_numpy()


def split_fixed_test(frame, dataset_name):
    config = DATASETS[dataset_name]
    if config["split"] == "home_group":
        cols = config["group_columns"]
        # Normalize missing address components so repeat listings of the same
        # known home stay in one group.
        keys = (frame[cols].astype("string").fillna("<missing>")
                .agg("|".join, axis=1))
        groups = pd.factorize(keys)[0]
        split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=4330)
        train_idx, test_idx = next(split.split(frame, groups=groups))
        return train_idx, test_idx
    if config["split"] == "california_region":
        # Keep the southern California latitude band wholly in the test set.
        test_mask = frame.latitude < 35.5
        test_idx = np.flatnonzero(test_mask.to_numpy())
        train_idx = np.flatnonzero((~test_mask).to_numpy())
        return train_idx, test_idx
    return train_test_split(np.arange(len(frame)), test_size=.2,
                            random_state=4330)


def cv_for(dataset_name, X, training_frame):
    if DATASETS[dataset_name]["split"] == "home_group":
        cols = DATASETS[dataset_name]["group_columns"]
        groups = pd.factorize(training_frame[cols].astype("string")
                              .fillna("<missing>").agg("|".join, axis=1))[0]
        cv = GroupKFold(n_splits=5)
        return list(cv.split(X, groups=groups)), groups
    if DATASETS[dataset_name]["split"] == "california_region":
        regions = spatial_regions(training_frame)
        cv = GroupKFold(n_splits=5)
        return list(cv.split(X, groups=regions)), None
    return list(KFold(n_splits=5, shuffle=True, random_state=4330).split(X)), None


def pipeline(dataset_name, model):
    frame = load_dataset(dataset_name)
    return Pipeline([("preprocess", make_preprocessor(frame[DATASETS[dataset_name]["features"]])),
                     ("model", model)])


def run_dataset(dataset_name):
    config = DATASETS[dataset_name]
    frame = load_dataset(dataset_name)
    features, target = config["features"], config["target"]
    train_idx, test_idx = split_fixed_test(frame, dataset_name)
    # Retain one test set for all nested training sizes.
    train_frame, test_frame = frame.iloc[train_idx], frame.iloc[test_idx]
    X_test = test_frame[features]
    y_test = test_frame[target].to_numpy(dtype=float)
    rng = np.random.default_rng(4330)
    train_order = rng.permutation(len(train_frame))
    max_n = len(train_order)
    requested_sizes = sorted(set([n for n in (100, 250, 500, 1000) if n < max_n] + [max_n]))
    out = []
    for n in requested_sizes:
        selected = train_order[:n]
        sample = train_frame.iloc[selected]
        X_train, y_train = sample[features], sample[target].to_numpy(dtype=float)
        cv_splits, _ = cv_for(dataset_name, X_train, sample)

        # Joint search uses the same folds for every (gamma, lambda) pair.
        estimator = pipeline(dataset_name, KernelRidgeRegressor(kernel="rbf"))
        search = GridSearchCV(
            estimator,
            {"model__lambda_": LAMBDAS, "model__gamma": GAMMAS},
            scoring="neg_root_mean_squared_error", cv=cv_splits,
            n_jobs=-1, refit=True,
        )
        tuning_start = time.perf_counter()
        search.fit(X_train, y_train)
        tuning_seconds = time.perf_counter() - tuning_start
        best = search.best_estimator_
        final_model = best.named_steps["model"]
        pred = best.predict(X_test)
        out.append({
            "dataset": dataset_name, "usable_rows": len(frame), "training_rows": n,
            "test_rows": len(test_frame), "model": "rbf_krr",
            "lambda": final_model.lambda_, "gamma": final_model.gamma,
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "mae": float(mean_absolute_error(y_test, pred)),
            "kernel_construction_seconds": final_model.kernel_seconds_,
            "fit_seconds": final_model.solve_seconds_,
            "tuning_seconds": tuning_seconds,
            "test_predictions": pred,
        })

        # Exact linear-kernel KRR / ridge check at the same reference lambda.
        linear = pipeline(dataset_name, KernelRidgeRegressor(
            lambda_=REFERENCE_LAMBDA, kernel="linear"))
        linear.fit(X_train, y_train)
        Xt_train = linear.named_steps["preprocess"].transform(X_train)
        Xt_test = linear.named_steps["preprocess"].transform(X_test)
        y_mean = float(np.mean(y_train))
        ridge = Ridge(alpha=n * REFERENCE_LAMBDA, fit_intercept=False)
        ridge.fit(Xt_train, y_train - y_mean)
        ridge_pred = ridge.predict(Xt_test) + y_mean
        linear_pred = linear.predict(X_test)
        diff = float(np.max(np.abs(linear_pred - ridge_pred)))
        out[-1]["linear_krr_rmse"] = float(np.sqrt(mean_squared_error(y_test, linear_pred)))
        out[-1]["linear_krr_mae"] = float(mean_absolute_error(y_test, linear_pred))
        out[-1]["ridge_rmse"] = float(np.sqrt(mean_squared_error(y_test, ridge_pred)))
        out[-1]["ridge_mae"] = float(mean_absolute_error(y_test, ridge_pred))
        out[-1]["linear_krr_ridge_max_abs_difference"] = diff
        out[-1]["linear_reference_lambda"] = REFERENCE_LAMBDA
        print(f"{dataset_name} n={n}: RBF lambda={final_model.lambda_}, gamma={final_model.gamma}, "
              f"RMSE={out[-1]['rmse']:.4g}, MAE={out[-1]['mae']:.4g}, "
              f"max |linear KRR-ridge|={diff:.3g}")
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default="housing")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = run_dataset(args.dataset)
    pd.DataFrame(rows).drop(columns=["test_predictions"]).to_csv(
        RESULTS_DIR / f"{args.dataset}_analysis.csv", index=False)
    print(f"Source: {DATASETS[args.dataset]['source']}")
    print(f"Usable rows: {rows[0]['usable_rows']}; price units: {DATASETS[args.dataset]['price_units']}")


if __name__ == "__main__":
    main()
