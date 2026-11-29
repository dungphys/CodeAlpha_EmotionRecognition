#!/usr/bin/env python3
"""Run the 1D and 2D CNN models from cnn.ipynb.

Usage:
    python src/cnn.py --model both
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
)
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MFCC_DIR = DEFAULT_ROOT / "data" / "extraction" / "mfcc_mat"
DEFAULT_OUTPUT_DIR = DEFAULT_ROOT / "data" / "output"
EMO = {
    "W": "anger", "L": "boredom", "E": "disgust", "A": "fear",
    "F": "happiness", "T": "sadness", "N": "neutral",
}
TEST_SPEAKERS = ["09", "14"]
VAL_SPEAKERS = ["10", "15"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def conv_block_1d(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(cin, cout, kernel_size=5, padding=2),
        nn.BatchNorm1d(cout),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class MFCCNet1D(nn.Module):
    def __init__(self, n_mfcc: int, n_classes: int, dropout: float = 0.5):
        super().__init__()
        nc1, nc2, nc3, nc4 = 64, 128, 128, 64
        self.features = nn.Sequential(
            conv_block_1d(n_mfcc, nc1),
            conv_block_1d(nc1, nc2),
            conv_block_1d(nc2, nc3),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(nc3, nc4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(nc4, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x.transpose(1, 2)))


def conv_block_2d(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=5, padding=2),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class MFCCNet2D(nn.Module):
    def __init__(self, n_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block_2d(1, 32),
            conv_block_2d(32, 128),
            conv_block_2d(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x.unsqueeze(1)))


def fix_len(mfcc: np.ndarray, length: int) -> np.ndarray:
    if mfcc.shape[0] >= length:
        return mfcc[:length]
    return np.pad(mfcc, ((0, length - mfcc.shape[0]), (0, 0)))


def read_mfcc_matrix(path: str) -> np.ndarray:
    """Read both headered and legacy headerless MFCC CSV files."""
    with open(path, "r", encoding="utf-8") as mfcc_file:
        first_fields = mfcc_file.readline().strip().split(",")

    if first_fields:
        try:
            numeric_fields = [float(field) for field in first_fields]
            has_header = all(field.is_integer() for field in numeric_fields)
        except (TypeError, ValueError):
            has_header = False
    else:
        has_header = False

    return pd.read_csv(path, header=0 if has_header else None).to_numpy(dtype=np.float32)


def load_data(mfcc_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, LabelEncoder, np.ndarray]:
    paths = sorted(glob.glob(str(mfcc_dir / "*.csv")))
    if not paths:
        raise FileNotFoundError(f"No MFCC CSV files found in {mfcc_dir}")

    mfccs, labels, groups = [], [], []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        if len(name) < 6:
            raise ValueError(f"Unexpected MFCC filename: {name}")
        mfccs.append(read_mfcc_matrix(path))
        groups.append(name[:2])
        labels.append(EMO[name[5]])

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    groups_array = np.asarray(groups)
    return np.asarray(mfccs, dtype=object), y, groups_array, encoder, np.asarray(labels)


def prepare_split(mfcc_dir: Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int, np.ndarray, LabelEncoder]:
    mfccs, y, groups, encoder, _ = load_data(mfcc_dir)

    is_test = np.isin(groups, TEST_SPEAKERS)
    is_val = np.isin(groups, VAL_SPEAKERS)
    is_train = ~(is_test | is_val)

    train_lengths = [mfcc.shape[0] for mfcc, train_mask in zip(mfccs, is_train) if train_mask]
    if not train_lengths:
        raise ValueError("The fixed train split contains no recordings")
    length = int(np.percentile(train_lengths, 95))

    speaker_stats = {}
    for speaker in np.unique(groups):
        frames = np.concatenate([mfcc for mfcc, group in zip(mfccs, groups) if group == speaker], axis=0)
        speaker_stats[speaker] = (frames.mean(0), frames.std(0) + 1e-8)

    X = np.stack([
        fix_len((mfcc - speaker_stats[group][0]) / speaker_stats[group][1], length)
        for mfcc, group in zip(mfccs, groups)
    ]).astype(np.float32)

    split = {
        "train": (X[is_train], y[is_train]),
        "val": (X[is_val], y[is_val]),
        "test": (X[is_test], y[is_test]),
    }
    n_mfcc = X.shape[2]
    print(f"T = {length}; train/val/test = {len(split['train'][0])}/{len(split['val'][0])}/{len(split['test'][0])}")
    return split, n_mfcc, groups, encoder


def augment(x: torch.Tensor, max_t: int = 25, max_f: int = 8, noise: float = 0.05) -> torch.Tensor:
    x = x.clone()
    batch_size, time_steps, features = x.shape
    for i in range(batch_size):
        t = np.random.randint(0, max_t + 1)
        t0 = np.random.randint(0, max(time_steps - t, 1))
        x[i, t0:t0 + t, :] = 0

        f = np.random.randint(0, max_f + 1)
        f0 = np.random.randint(0, max(features - f, 1))
        x[i, :, f0:f0 + f] = 0
    return x + noise * torch.randn_like(x)


def make_loader(X: np.ndarray, y: np.ndarray, shuffle: bool, batch_size: int = 16) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets, predictions = [], []
    for x, y in loader:
        targets.append(y.numpy())
        predictions.append(model(x.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(targets), np.concatenate(predictions)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weights: np.ndarray,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> tuple[nn.Module, list[float], list[float], list[int]]:
    model.to(device)

    decay, no_decay = [], []
    for _, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim <= 1 else decay).append(parameter)

    optimizer = optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)

    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=3)
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - 3, 1), eta_min=1e-5
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[3]
    ) if epochs >= 4 else warmup

    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.1,
    )
    best_uar = -1.0
    best_state = None
    bad_epochs = 0
    train_uar, val_uar, epoch_numbers = [], [], []
    train_eval_loader = make_loader(X_train, y_train, False)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = augment(x).to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(y)

        y_train_true, y_train_pred = predict(model, train_eval_loader, device)
        y_val_true, y_val_pred = predict(model, val_loader, device)
        train_score = balanced_accuracy_score(y_train_true, y_train_pred)
        val_score = balanced_accuracy_score(y_val_true, y_val_pred)

        train_uar.append(train_score)
        val_uar.append(val_score)
        epoch_numbers.append(epoch + 1)
        scheduler.step()

        print(f"epoch {epoch + 1:3d} | loss {total_loss / len(train_loader.dataset):.3f} "
            f"| train UAR {train_score:.3f} | val UAR {val_score:.3f}")

        if val_score > best_uar:
            best_uar = val_score
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 15:
                print(f"early stop at epoch {epoch + 1} (best val UAR {best_uar:.3f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, train_uar, val_uar, epoch_numbers


def run_cnn(
    model_factory,
    split: dict[str, tuple[np.ndarray, np.ndarray]],
    n_classes: int,
    seed: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device: torch.device,
):
    set_seed(seed)
    X_train, y_train = split["train"]
    X_val, y_val = split["val"]
    X_test, y_test = split["test"]

    counts = np.bincount(y_train, minlength=n_classes)
    class_weights = counts.sum() / (n_classes * np.maximum(counts, 1))

    model = model_factory()
    model, train_uar, val_uar, epochs_run = train_model(
        model,
        make_loader(X_train, y_train, True, batch_size),
        make_loader(X_val, y_val, False, batch_size),
        X_train,
        y_train,
        class_weights,
        epochs,
        lr,
        weight_decay,
        device,
    )

    model.eval()
    probabilities = []
    targets = []
    with torch.no_grad():
        for x, y in make_loader(X_test, y_test, False, batch_size):
            probabilities.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
            targets.append(y.numpy())

    y_true = np.concatenate(targets)
    probs = np.concatenate(probabilities)
    y_pred = probs.argmax(axis=1)
    print(f"seed {seed} | TEST acc {accuracy_score(y_true, y_pred):.3f} "
        f"| UAR {balanced_accuracy_score(y_true, y_pred):.3f}")

    return model, train_uar, val_uar, epochs_run, y_true, y_pred, probs


def run_seeds(
    model_name: str,
    model_factory,
    split: dict[str, tuple[np.ndarray, np.ndarray]],
    n_classes: int,
    seeds: list[int],
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    rows = []
    labels = np.arange(n_classes)
    for seed in seeds:
        _, train_uar, val_uar, epochs_run, y_true, y_pred, probs = run_cnn(
            model_factory, split, n_classes, seed, epochs, lr,
            weight_decay, batch_size, device,
        )
        rows.append({
            "seed": seed,
            "accuracy": accuracy_score(y_true, y_pred),
            "UAR": balanced_accuracy_score(y_true, y_pred),
            "macro_precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        })

    return pd.DataFrame(rows).set_index("seed")


def save_report(
    model_name: str,
    results: pd.DataFrame,
    encoder: LabelEncoder,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_uar: list[float],
    val_uar: list[float],
    epochs_run: list[int],
    output_dir: Path,
    lr: float,
    weight_decay: float,
    epochs: int
) -> None:
    results.to_csv(output_dir / f"cnn_{model_name}_seed_results_lr_{lr}_w_{weight_decay}_epochs_{epochs}.csv")
    summary = pd.DataFrame({"mean": results.mean(), "stdev": results.std(ddof=1)})
    summary.to_csv(output_dir / f"cnn_{model_name}_summary_lr_{lr}_w_{weight_decay}_epochs_{epochs}.csv")

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(encoder.classes_)))
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=encoder.classes_).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"{model_name.upper()} CNN: Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(output_dir / f"cnn_{model_name}_confusion_matrix_lr_{lr}_w_{weight_decay}_epochs_{epochs}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs_run, train_uar, color="red", marker="o", label="Train UAR")
    ax.plot(epochs_run, val_uar, color="blue", marker="o", label="Validation UAR")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("UAR")
    ax.set_title(f"{model_name.upper()} CNN: Train and Validation Curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"cnn_{model_name}_learning_curves_lr_{lr}_w_{weight_decay}_epochs_{epochs}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"{classification_report(y_true, y_pred, labels=np.arange(len(encoder.classes_)), target_names=encoder.classes_, zero_division=0)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 1D and 2D MFCC CNN models")
    parser.add_argument("--mfcc-dir", type=Path, default=DEFAULT_MFCC_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", choices=["1d", "2d", "both"], default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split, n_mfcc, _, encoder = prepare_split(args.mfcc_dir)
    n_classes = len(encoder.classes_)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print(f"Device: {device}; classes: {list(encoder.classes_)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    models = [args.model] if args.model != "both" else ["1d", "2d"]
    for model_name in models:
        if model_name == "1d":
            epochs = args.epochs if args.epochs is not None else 35
            lr = args.lr if args.lr is not None else 3e-4
            weight_decay = args.weight_decay if args.weight_decay is not None else 8e-3
            factory = lambda: MFCCNet1D(n_mfcc, n_classes)
        else:
            epochs = args.epochs if args.epochs is not None else 40
            lr = args.lr if args.lr is not None else 5e-4
            weight_decay = args.weight_decay if args.weight_decay is not None else 2e-3
            factory = lambda: MFCCNet2D(n_classes)

        print(f"Running {model_name.upper()} CNN")
        results = run_seeds(
            model_name, factory, split, n_classes, args.seeds,
            epochs, lr, weight_decay, args.batch_size, device,
        )
        print(results.round(3))

        first_seed = run_cnn(
            factory, split, n_classes, 42, epochs,
            lr, weight_decay, args.batch_size, device,
        )
        _, train_uar, val_uar, epochs_run, y_true, y_pred, _ = first_seed
        save_report(
            model_name, results, encoder, y_true, y_pred,
            train_uar, val_uar, epochs_run, args.output_dir,
            lr, weight_decay, epochs
        )

    print(f"Saved CNN reports to {args.output_dir}")


if __name__ == "__main__":
    main()
