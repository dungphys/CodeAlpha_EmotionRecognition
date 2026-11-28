#!/usr/bin/env python3
"""Extract MFCC features from the Emo-DB dataset.

Usage:
    python src/features_extract.py

The script downloads/loads Emo-DB with audb, filters low-confidence recordings,
extracts frame-level MFCC matrices, and creates the processed datasets under
data/extraction.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import audb
import audformat
import librosa
import numpy as np
import pandas as pd
from scipy.fft import dct


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = DEFAULT_ROOT / "data" / "extraction"


def load_emodb_metadata() -> pd.DataFrame:
    """Load Emo-DB metadata and combine speaker and emotion tables."""
    db = audb.load("emodb", version="2.0.0", full_path=True, verbose=True)
    return audformat.utils.concat([
        db["files"].get(map={"speaker": ["speaker", "gender", "age"]}),
        db["emotion"].get(),
    ])


def filter_metadata(
    metadata: pd.DataFrame,
    confidence_threshold: float = 0.7,
    naturalness_threshold: float = 0.5,
) -> pd.DataFrame:
    """Keep recordings that satisfy both confidence thresholds."""
    filtered = metadata[
        (metadata["emotion.confidence"] > confidence_threshold)
        & (metadata["emotion.naturalness"] > naturalness_threshold)
    ].reset_index()
    return filtered


def preemphasize(signal: np.ndarray, alpha: float = 0.96) -> np.ndarray:
    """Apply a pre-emphasis filter to an audio signal."""
    signal = np.asarray(signal)
    if signal.size == 0:
        return signal.copy()
    return np.append(signal[0], signal[1:] - alpha * signal[:-1])


def frame_signal(
    signal: np.ndarray,
    frame_length: int,
    frame_step: int,
) -> np.ndarray:
    """Split a signal into zero-padded, equally sized frames."""
    signal = np.asarray(signal)
    if frame_length <= 0 or frame_step <= 0:
        raise ValueError("frame_length and frame_step must be positive")

    signal_length = len(signal)
    num_frames = int(np.ceil(float(np.abs(signal_length - frame_length)) / frame_step))
    pad_length = num_frames * frame_step + frame_length
    pad_signal = np.append(signal, np.zeros(max(0, pad_length - signal_length)))

    indices = (
        np.tile(np.arange(frame_length), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_length, 1)).T
    )
    return pad_signal[indices]


def build_mel_filterbank(
    sample_rate: int,
    nfft: int,
    nfilt: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a triangular Mel filter bank and its Hz point bins."""
    low_freq_mel = 0.0
    high_freq_mel = 2595 * np.log10(1 + (sample_rate / 2) / 700)
    mel_points = np.linspace(low_freq_mel, high_freq_mel, nfilt + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bins = np.floor((nfft + 1) * hz_points / sample_rate)

    fbank = np.zeros((nfilt, int(np.floor(nfft / 2 + 1))))
    for m in range(1, nfilt + 1):
        left = int(bins[m - 1])
        center = int(bins[m])
        right = int(bins[m + 1])

        if center > left:
            fbank[m - 1, left:center] = (
                np.arange(left, center) - bins[m - 1]
            ) / (bins[m] - bins[m - 1])
        if right > center:
            fbank[m - 1, center:right] = (
                bins[m + 1] - np.arange(center, right)
            ) / (bins[m + 1] - bins[m])

    return fbank, bins


def extract_mfcc(
    signal: np.ndarray,
    sample_rate: int,
    *,
    alpha: float,
    frame_length: int,
    frame_step: int,
    nfilt: int,
    nfft: int,
    num_ceps: int,
) -> np.ndarray:
    """Extract a (frames, coefficients) MFCC matrix from one signal."""
    emphasized = preemphasize(signal, alpha)
    frames = frame_signal(emphasized, frame_length, frame_step)
    windowed = frames * np.hamming(frame_length)

    fft_magnitude = np.absolute(np.fft.rfft(windowed, n=nfft))
    power = (1.0 / nfft) * (fft_magnitude ** 2)

    fbank, _ = build_mel_filterbank(sample_rate, nfft, nfilt)
    filter_energies = np.dot(power, fbank.T)
    filter_energies = np.where(
        filter_energies == 0,
        np.finfo(float).eps,
        filter_energies,
    )
    log_filter_energies = 10 * np.log10(filter_energies)

    return dct(log_filter_energies, type=2, axis=1, norm="ortho")[:, :num_ceps]


def calculate_delta_mfcc(mfcc: np.ndarray, width: int = 9, order: int = 1) -> np.ndarray:
    """Calculate MFCC delta features."""
    mfcc = np.asarray(mfcc)
    if mfcc.ndim != 2 or mfcc.shape[0] < 3:
        raise ValueError("mfcc must be 2D and contain at least 3 frames")

    width = min(width, mfcc.shape[0] if mfcc.shape[0] % 2 else mfcc.shape[0] - 1)
    if width < 3:
        raise ValueError("At least 3 frames are required to calculate deltas")

    return librosa.feature.delta(mfcc, width=width, order=order, axis=0)


def to_feature_dataframe(
    values: np.ndarray,
    prefix: str,
    num_ceps: int,
    index: Iterable[int],
) -> pd.DataFrame:
    columns = [f"{prefix}{k + 1}" for k in range(num_ceps)]
    return pd.DataFrame(values, columns=columns, index=index)


def extract_features(
    output_dir: Path,
    *,
    confidence_threshold: float = 0.7,
    naturalness_threshold: float = 0.5,
    alpha: float = 0.96,
    frame_size: float = 0.025,
    frame_stride: float = 0.010,
    nfilt: int = 40,
    nfft: int = 1024,
    num_ceps: int = 16,
) -> tuple[pd.DataFrame, int]:
    """Run the full Emo-DB feature-extraction pipeline."""
    metadata = load_emodb_metadata()
    clean_df = filter_metadata(metadata, confidence_threshold, naturalness_threshold)
    print(f"Kept {len(clean_df)} out of {len(metadata)} samples.")

    if clean_df.empty:
        raise ValueError("No recordings remain after metadata filtering")

    signals: list[np.ndarray] = []
    sample_rates: list[int] = []
    for audio_file in clean_df["file"]:
        signal, sample_rate = librosa.load(audio_file)
        signals.append(signal)
        sample_rates.append(sample_rate)

    if len(set(sample_rates)) != 1:
        raise ValueError("All audio files must have the same sample rate")

    sample_rate = sample_rates[0]
    frame_length = int(round(frame_size * sample_rate))
    frame_step = int(round(frame_stride * sample_rate))

    mfcc_matrices: list[np.ndarray] = []
    mfcc_means: list[np.ndarray] = []
    mfcc_stds: list[np.ndarray] = []
    delta_means: list[np.ndarray] = []
    delta_stds: list[np.ndarray] = []

    output_dir = Path(output_dir)
    mfcc_dir = output_dir / "mfcc_mat"
    mfcc_dir.mkdir(parents=True, exist_ok=True)

    for audio_file, signal in zip(clean_df["file"], signals):
        mfcc = extract_mfcc(
            signal,
            sample_rate,
            alpha=alpha,
            frame_length=frame_length,
            frame_step=frame_step,
            nfilt=nfilt,
            nfft=nfft,
            num_ceps=num_ceps,
        )
        mfcc_matrices.append(mfcc)

        name = Path(audio_file).stem
        pd.DataFrame(mfcc).to_csv(mfcc_dir / f"{name}.csv", index=False)

        delta = calculate_delta_mfcc(mfcc)
        mfcc_means.append(np.mean(mfcc, axis=0))
        mfcc_stds.append(np.std(mfcc, axis=0))
        delta_means.append(np.mean(delta, axis=0))
        delta_stds.append(np.std(delta, axis=0))

    n_mfcc = len(mfcc_means[0])
    index = clean_df.index
    combined = pd.concat([
        clean_df,
        to_feature_dataframe(np.asarray(mfcc_means), "mfcc_mean_", n_mfcc, index),
        to_feature_dataframe(np.asarray(mfcc_stds), "mfcc_std_", n_mfcc, index),
        to_feature_dataframe(np.asarray(delta_means), "delta_mean_", n_mfcc, index),
        to_feature_dataframe(np.asarray(delta_stds), "delta_std_", n_mfcc, index),
    ], axis=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "meta_mean_std_mfcc.csv", index=False)

    return combined, len(mfcc_matrices)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Emo-DB MFCC features")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--confidence-threshold", type=float, default=0.7)
    parser.add_argument("--naturalness-threshold", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.96)
    parser.add_argument("--frame-size", type=float, default=0.025)
    parser.add_argument("--frame-stride", type=float, default=0.010)
    parser.add_argument("--nfilt", type=int, default=40)
    parser.add_argument("--nfft", type=int, default=1024)
    parser.add_argument("--num-ceps", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    combined, count = extract_features(
        args.output_dir,
        confidence_threshold=args.confidence_threshold,
        naturalness_threshold=args.naturalness_threshold,
        alpha=args.alpha,
        frame_size=args.frame_size,
        frame_stride=args.frame_stride,
        nfilt=args.nfilt,
        nfft=args.nfft,
        num_ceps=args.num_ceps,
    )
    print(f"Extracted MFCC features for {count} recordings.")
    print(f"Saved summary data to {args.output_dir / 'meta_mean_std_mfcc.csv'}")
    print(f"Saved frame matrices to {args.output_dir / 'mfcc_mat'}")


if __name__ == "__main__":
    main()
