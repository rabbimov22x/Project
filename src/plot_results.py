"""Generate report figures from the revised experiment CSV outputs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
COLORS = {
    "ols": "#d97943",
    "ridge": "#5178a5",
    "linear_krr": "#9373b2",
    "rbf_krr": "#176b55",
}
LABELS = {
    "ols": "OLS",
    "ridge": "Ridge",
    "linear_krr": "Linear KRR",
    "rbf_krr": "RBF KRR",
}


def metric_figure(frame, dataset, output):
    subset = frame[frame.dataset == dataset]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, metric, title in zip(
        axes, ("rmse", "mae"), ("Held-out RMSE", "Held-out MAE")
    ):
        for model in ("ols", "ridge", "linear_krr", "rbf_krr"):
            rows = subset[subset.model == model].sort_values("training_rows")
            if rows.empty:
                continue
            # Ridge and linear KRR are mathematically the same at alpha=n*lambda.
            if model == "linear_krr":
                continue
            axis.plot(rows.training_rows, rows[metric], marker="o",
                      linewidth=2.2, color=COLORS[model], label=LABELS[model])
        axis.set_title(title)
        axis.set_xlabel("Training rows")
        axis.set_ylabel("Price units")
        axis.grid(alpha=.25)
        axis.legend(frameon=False)
    fig.suptitle(f"{dataset}: held-out model error", x=.08, ha="left", fontsize=15)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def runtime_figure(frame, dataset, output):
    subset = frame[frame.dataset == dataset]
    sizes = sorted(subset.training_rows.unique())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    series = [
        ("kernel_construction_seconds", "Kernel build time", ("linear_krr", "rbf_krr")),
        ("fit_seconds", "Final solver fit time", ("ols", "ridge", "linear_krr", "rbf_krr")),
        ("tuning_seconds", "Grid-search wall time", ("ridge", "rbf_krr")),
    ]
    for axis, (column, title, models) in zip(axes, series):
        for model in models:
            rows = subset[subset.model == model].sort_values("training_rows")
            if rows.empty or not (rows[column] > 0).any():
                continue
            axis.plot(rows.training_rows, rows[column], marker="o",
                      linewidth=2, color=COLORS[model], label=LABELS[model])
        axis.set_title(title)
        axis.set_xlabel("Training rows")
        axis.set_ylabel("Seconds (log scale)")
        axis.set_yscale("log")
        axis.grid(alpha=.25, which="both")
        axis.legend(frameon=False, fontsize=9)
    fig.suptitle(f"{dataset}: computation time", x=.06, ha="left", fontsize=15)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def prediction_figures(frame, dataset, output_predictions, output_residuals):
    subset = frame[frame.dataset == dataset]
    max_n = subset.training_rows.max()
    subset = subset[subset.training_rows == max_n]
    model_order = ["ols", "ridge", "linear_krr", "rbf_krr"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    limits = [min(subset.actual.min(), subset.prediction.min()),
              max(subset.actual.max(), subset.prediction.max())]
    for axis, model in zip(axes.ravel(), model_order):
        rows = subset[subset.model == model]
        if rows.empty:
            axis.set_visible(False)
            continue
        axis.scatter(rows.actual, rows.prediction, s=12, alpha=.38,
                     color=COLORS[model], edgecolors="none")
        axis.plot(limits, limits, color="#253630", linestyle="--", linewidth=1)
        axis.set_title(LABELS[model])
        axis.set_xlabel("Actual price")
        axis.set_ylabel("Predicted price")
        axis.grid(alpha=.2)
    fig.suptitle(f"{dataset}: predictions at {max_n} training rows", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_predictions, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for axis, model in zip(axes.ravel(), model_order):
        rows = subset[subset.model == model]
        if rows.empty:
            axis.set_visible(False)
            continue
        residuals = rows.actual - rows.prediction
        axis.scatter(rows.prediction, residuals, s=12, alpha=.38,
                     color=COLORS[model], edgecolors="none")
        axis.axhline(0, color="#253630", linestyle="--", linewidth=1)
        axis.set_title(LABELS[model])
        axis.set_xlabel("Predicted price")
        axis.set_ylabel("Actual − predicted")
        axis.grid(alpha=.2)
    fig.suptitle(f"{dataset}: residuals at {max_n} training rows", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_residuals, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    metrics_path = RESULTS_DIR / "model_results.csv"
    predictions_path = RESULTS_DIR / "final_predictions.csv"
    metrics = pd.read_csv(metrics_path)
    predictions = pd.read_csv(predictions_path)
    for dataset in metrics.dataset.unique():
        output_dir = RESULTS_DIR / dataset
        output_dir.mkdir(parents=True, exist_ok=True)
        metric_figure(metrics, dataset, output_dir / "metrics.png")
        runtime_figure(metrics, dataset, output_dir / "runtime.png")
        prediction_figures(
            predictions, dataset,
            output_dir / "predictions.png", output_dir / "residuals.png")
        print(f"Wrote current figures for {dataset} to {output_dir}")


if __name__ == "__main__":
    main()
