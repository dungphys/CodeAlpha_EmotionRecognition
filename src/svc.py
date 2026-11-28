#!/usr/bin/env python3
"""Run the SVC baseline from the svc.ipynb notebook.

Usage:
    python src/svc.py

The script performs leave-one-speaker-out cross-validation and compares
models with and without PCA across C and gamma values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = DEFAULT_ROOT / "data" / "extraction" / "meta_mean_std_mfcc.csv"
DEFAULT_OUTPUT_DIR = DEFAULT_ROOT / "data" / "extraction"


def load_data(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, list[str]], np.ndarray]:
    """Load processed MFCC data and construct features and cross-validation groups."""
    df = pd.read_csv(path)

    required = {"gender", "age", "speaker", "emotion", "emotion.confidence"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    stat_columns = [
        column for column in df.columns
        if column.startswith(("mfcc_mean_", "mfcc_std_", "delta_mean_", "delta_std_"))
    ]
    if not stat_columns:
        raise ValueError("No MFCC statistical feature columns found")

    X = df[stat_columns].copy()
    X["gender"] = (df["gender"] == "male").astype(int)
    X["age"] = df["age"].astype(float)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["emotion"])

    confidence = df["emotion.confidence"].astype(float)
    weights = (confidence / confidence.mean()).to_numpy()

    configs = {
        "acoustic only": stat_columns,
        "acoustic_w_gender_age": stat_columns + ["gender", "age"],
    }

    return df, X, y, configs, weights


def make_model(with_pca: bool) -> Pipeline:
    """Create the RBF SVC pipeline used in the notebook."""
    steps: list[tuple[str, object]] = [("scale", StandardScaler())]
    if with_pca:
        steps.append(("pca", PCA(n_components=0.95)))
    steps.append(("svc", SVC(
        kernel="rbf",
        C=1.5,
        gamma="scale",
        decision_function_shape="ovr",
        random_state=42,
    )))
    return Pipeline(steps)


def train_model(
    model: Pipeline,
    C: float,
    gamma: float,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray,
    configs: dict[str, list[str]],
) -> list[dict[str, float | str]]:
    """Evaluate all feature configurations for one C/gamma combination."""
    rows: list[dict[str, float | str]] = []
    logo = LeaveOneGroupOut()

    for name, columns in configs.items():
        candidate = clone(model).set_params(svc__C=C, svc__gamma=gamma)
        test_balanced, test_f1 = [], []
        train_balanced, train_f1 = [], []

        for train_indices, test_indices in logo.split(X, y, groups):
            class_weights = compute_sample_weight("balanced", y[train_indices])
            combined_weights = weights[train_indices] * class_weights
            combined_weights = combined_weights / combined_weights.mean()

            candidate.fit(
                X.iloc[train_indices][columns],
                y[train_indices],
                svc__sample_weight=combined_weights,
            )
            test_predictions = candidate.predict(X.iloc[test_indices][columns])
            train_predictions = candidate.predict(X.iloc[train_indices][columns])

            test_balanced.append(balanced_accuracy_score(y[test_indices], test_predictions))
            test_f1.append(f1_score(y[test_indices], test_predictions, average="macro", zero_division=0))
            train_balanced.append(balanced_accuracy_score(y[train_indices], train_predictions))
            train_f1.append(f1_score(y[train_indices], train_predictions, average="macro", zero_division=0))

        rows.append({
            "config": name,
            "C": C,
            "gamma": gamma,
            "test_balanced_acc": np.mean(test_balanced),
            "test_balanced_acc_std": np.std(test_balanced),
            "train_balanced_acc": np.mean(train_balanced),
            "train_balanced_acc_std": np.std(train_balanced),
            "test_f1": np.mean(test_f1),
            "test_f1_std": np.std(test_f1),
            "train_f1": np.mean(train_f1),
            "train_f1_std": np.std(train_f1),
        })

    return rows


def heatmap(
    ax: plt.Axes,
    data: pd.DataFrame,
    value: str,
    title: str,
    cmap: str = "viridis",
) -> None:
    """Draw one parameter heatmap using the notebook's pivot convention."""
    pivot = data.pivot(index="C", columns="gamma", values=value).sort_index().sort_index(axis=1)
    image = ax.imshow(pivot.values, origin="lower", aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{gamma:.1e}" for gamma in pivot.columns], rotation=45)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{C:.3g}" for C in pivot.index])
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.set_title(title)

    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            ax.text(
                column,
                row,
                f"{pivot.values[row, column]:.2f}",
                ha="center",
                va="center",
                color="w",
                fontsize=7,
            )
    plt.colorbar(image, ax=ax)


def run_sweep(
    model: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray,
    configs: dict[str, list[str]],
    C_values: np.ndarray,
    gamma_values: np.ndarray,
) -> pd.DataFrame:
    """Run the full C/gamma sweep for one PCA configuration."""
    rows: list[dict[str, float | str]] = []
    total = len(C_values) * len(gamma_values)
    completed = 0

    for C in C_values:
        for gamma in gamma_values:
            print(f"C={C:g}, gamma={gamma:g}")
            rows.extend(train_model(model, C, gamma, X, y, groups, weights, configs))
            completed += 1

    print(f"Completed {completed}/{total} parameter combinations")
    return pd.DataFrame(rows)


def save_heatmaps(results: pd.DataFrame, configs: dict[str, list[str]], output_path: Path, title_suffix: str) -> None:
    """Save balanced-accuracy, F1, and train-test-gap heatmaps."""
    names = list(configs.keys())
    fig, axes = plt.subplots(len(names), 3, figsize=(18, 4.2 * len(names)))
    axes = np.atleast_2d(axes)

    for row, name in enumerate(names):
        subset = results[results["config"] == name].copy()
        subset["gap_acc"] = subset["train_balanced_acc"] - subset["test_balanced_acc"]
        heatmap(axes[row, 0], subset, "test_balanced_acc", f"{name}: test balanced acc")
        heatmap(axes[row, 1], subset, "test_f1", f"{name}: test macro F1")
        heatmap(axes[row, 2], subset, "gap_acc", f"{name}: train - test acc", cmap="magma")

    fig.suptitle(title_suffix)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the SVC baseline with leave-one-speaker-out CV")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--c-min", type=float, default=0.1)
    parser.add_argument("--c-max", type=float, default=100.0)
    parser.add_argument("--c-count", type=int, default=12)
    parser.add_argument("--gamma-min", type=float, default=1e-4)
    parser.add_argument("--gamma-max", type=float, default=1e-1)
    parser.add_argument("--gamma-count", type=int, default=12)
    parser.add_argument("--no-plot", action="store_true", help="Skip creating heatmap PNG files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, X, y, configs, weights = load_data(args.input)
    groups = df["speaker"].to_numpy()

    C_values = np.logspace(np.log10(args.c_min), np.log10(args.c_max), args.c_count)
    gamma_values = np.logspace(np.log10(args.gamma_min), np.log10(args.gamma_max), args.gamma_count)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Running SVC with PCA")
    with_pca = run_sweep(make_model(True), X, y, groups, weights, configs, C_values, gamma_values)
    with_pca.to_csv(args.output_dir / "svc_with_pca_results.csv", index=False)
    if not args.no_plot:
        save_heatmaps(with_pca, configs, args.output_dir / "svc_with_pca_heatmaps.png", "SVC with PCA")

    print("Running SVC without PCA")
    without_pca = run_sweep(make_model(False), X, y, groups, weights, configs, C_values, gamma_values)
    without_pca.to_csv(args.output_dir / "svc_without_pca_results.csv", index=False)
    if not args.no_plot:
        save_heatmaps(without_pca, configs, args.output_dir / "svc_without_pca_heatmaps.png", "SVC without PCA")

    print(f"Saved PCA results to {args.output_dir / 'svc_with_pca_results.csv'}")
    print(f"Saved no-PCA results to {args.output_dir / 'svc_without_pca_results.csv'}")


if __name__ == "__main__":
    main()
