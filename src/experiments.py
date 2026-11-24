import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV

from preprocessing import DATA_DIR, DATASETS, prepare_dataset
from kernel_ridge import KernelRidgeRegressor


PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

RIDGE_GRID = {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
LINEAR_KRR_GRID = {"lambda_": [1e-4, 1e-3, 1e-2, 1e-1, 1.0]}
RBF_KRR_GRID = {
    "lambda_": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    "gamma": [1e-3, 1e-2, 1e-1, 1.0],
}


def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_test)
    predict_seconds = time.perf_counter() - start

    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    return {
        "model": name,
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "parameters": model.get_params(),
        "predictions": predictions,
    }


def tune_model(model, grid, X_train, y_train):
    search = GridSearchCV(
        model,
        grid,
        scoring="neg_root_mean_squared_error",
        cv=5,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_


def plot_predictions(dataset_name, y_test, predictions, model_name):
    dataset_dir = RESULTS_DIR / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7, 7))
    axis.scatter(y_test, predictions, alpha=0.55)
    limits = [
        min(y_test.min(), predictions.min()),
        max(y_test.max(), predictions.max()),
    ]
    axis.plot(limits, limits, "k--", linewidth=1)
    axis.set_xlabel("Actual price")
    axis.set_ylabel("Predicted price")
    axis.set_title(f"{dataset_name}: {model_name}")
    figure.tight_layout()
    figure.savefig(dataset_dir / f"{model_name}_predictions.png", dpi=150)
    residuals = y_test - predictions
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(predictions, residuals, alpha=0.55)
    axis.axhline(0.0, color="k", linestyle="--", linewidth=1)
    axis.set_xlabel("Predicted price")
    axis.set_ylabel("Residual")
    axis.set_title(f"{dataset_name}: {model_name} residuals")
    figure.tight_layout()
    figure.savefig(dataset_dir / f"{model_name}_residuals.png", dpi=150)
    plt.close(figure)


def run_dataset(dataset_name, sample_sizes):
    rows = []
    raw_data = DATA_DIR / DATASETS[dataset_name]["file"]
    row_count = pd.read_csv(raw_data).shape[0]

    for sample_size in sample_sizes:
        if row_count < sample_size:
            continue

        X_train, X_test, y_train, y_test = prepare_dataset(
            dataset_name,
            sample_size=sample_size,
        )
        train_rows = len(y_train)

        candidates = [
            (
                "linear",
                LinearRegression(),
                {},
            ),
            (
                "ridge",
                Ridge(),
                RIDGE_GRID,
            ),
            (
                "linear_krr",
                KernelRidgeRegressor(kernel="linear"),
                LINEAR_KRR_GRID,
            ),
            (
                "rbf_krr",
                KernelRidgeRegressor(kernel="rbf"),
                RBF_KRR_GRID,
            ),
        ]

        best_predictions = None
        best_model_name = None
        best_rmse = float("inf")
        for model_name, model, grid in candidates:
            tuned_model = (
                tune_model(model, grid, X_train, y_train)
                if grid
                else model
            )
            result = evaluate_model(
                model_name,
                tuned_model,
                X_train,
                y_train,
                X_test,
                y_test,
            )
            rows.append({
                "dataset": dataset_name,
                "requested_sample": sample_size,
                "training_rows": train_rows,
                "model": model_name,
                "rmse": result["rmse"],
                "mae": result["mae"],
                "r2": result["r2"],
                "fit_seconds": result["fit_seconds"],
                "predict_seconds": result["predict_seconds"],
                "parameters": str(result["parameters"]),
            })

            if result["rmse"] < best_rmse:
                best_rmse = result["rmse"]
                best_model_name = model_name
                best_predictions = result["predictions"]

        plot_predictions(
            dataset_name,
            y_test,
            best_predictions,
            f"{best_model_name}_{train_rows}",
        )

    return rows


def plot_runtime(rows):
    frame = pd.DataFrame(rows)
    for dataset_name, dataset_rows in frame.groupby("dataset"):
        figure, axis = plt.subplots(figsize=(8, 5))
        for model_name, model_rows in dataset_rows.groupby("model"):
            axis.plot(
                model_rows["training_rows"],
                model_rows["fit_seconds"],
                marker="o",
                label=model_name,
            )
        axis.set_xlabel("Training rows")
        axis.set_ylabel("Fit time (seconds)")
        axis.set_title(f"{dataset_name}: training runtime")
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            RESULTS_DIR / dataset_name / "runtime.png",
            dpi=150,
        )
        plt.close(figure)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for dataset_name, config in DATASETS.items():
        data_path = DATA_DIR / config["file"]
        if not data_path.is_file():
            print(f"Skipping {dataset_name}: {data_path} not found")
            continue
        row_count = pd.read_csv(data_path).shape[0]
        sample_sizes = [
            size
            for size in (500, 1000, 2000, 5000)
            if size <= row_count
        ]
        print(f"Running {dataset_name}...")
        rows.extend(run_dataset(dataset_name, sample_sizes))

    if not rows:
        raise RuntimeError("No datasets were available to run")

    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS_DIR / "model_results.csv", index=False)
    plot_runtime(rows)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
