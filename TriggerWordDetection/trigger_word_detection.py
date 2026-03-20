from __future__ import annotations

"""CS230-style trigger-word detection baseline (Python).

This baseline uses simple frame-energy features + logistic regression for
binary keyword spotting (trigger word present vs absent).

Folder structure:
<dataset_root>/
  positive/   # audio clips that contain trigger word
  negative/   # audio clips that do not contain trigger word

Audio format expected: WAV (PCM mono/stereo, 16-bit preferred).
"""

import argparse
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV file and return normalized mono signal and sample rate.

    Supported in this baseline: 16-bit PCM WAV.
    Stereo (or multi-channel) is averaged to mono.
    """

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise ValueError(f"Only 16-bit PCM WAV supported in this baseline: {path}")

    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    data = data / 32768.0
    return data, sample_rate


def frame_energy_features(signal: np.ndarray, num_frames: int = 40) -> np.ndarray:
    """Extract coarse frame-energy features and standardize them.

    Steps:
    1) Split signal into equal-sized frames.
    2) Compute mean squared amplitude per frame.
    3) Normalize feature vector (zero mean, unit std).
    """

    if len(signal) == 0:
        return np.zeros(num_frames, dtype=np.float32)

    frame_len = max(1, len(signal) // num_frames)
    feats = []
    for i in range(num_frames):
        start = i * frame_len
        end = len(signal) if i == num_frames - 1 else min(len(signal), (i + 1) * frame_len)
        frame = signal[start:end]
        if len(frame) == 0:
            feats.append(0.0)
        else:
            feats.append(float(np.mean(frame**2)))

    vec = np.array(feats, dtype=np.float32)
    vec = (vec - np.mean(vec)) / (np.std(vec) + 1e-6)
    return vec


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Map logits to probabilities in [0, 1]."""

    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class LogisticModel:
    """Container for learned logistic regression parameters."""

    w: np.ndarray
    b: float


def train_logistic_regression(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.05,
    num_iterations: int = 3000,
    print_every: int = 200,
) -> LogisticModel:
    """Train binary logistic regression using BCE loss and gradient descent.

    x shape: (num_features, m)
    y shape: (1, m)
    """

    n_features = x.shape[0]
    m = x.shape[1]

    w = np.zeros((n_features, 1), dtype=np.float32)
    b = 0.0

    for i in range(num_iterations):
        # Forward pass.
        a = sigmoid(w.T @ x + b)
        cost = -(1.0 / m) * np.sum(y * np.log(a + 1e-12) + (1.0 - y) * np.log(1.0 - a + 1e-12))

        # Backward pass.
        dw = (1.0 / m) * (x @ (a - y).T)
        db = float((1.0 / m) * np.sum(a - y))

        # Gradient descent parameter update.
        w = w - learning_rate * dw
        b = b - learning_rate * db

        if print_every > 0 and i % print_every == 0:
            print(f"Binary Cross-Entropy loss after iter {i}: {float(cost):.6f}")

    return LogisticModel(w=w, b=b)


def predict_probability(model: LogisticModel, x: np.ndarray) -> float:
    """Return trigger-word probability for one feature vector."""

    return float(sigmoid(model.w.T @ x + model.b).squeeze())


def load_dataset(dataset_root: Path, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Load positive/negative WAV clips and build (x, y) arrays."""

    pos_dir = dataset_root / "positive"
    neg_dir = dataset_root / "negative"
    if not pos_dir.exists() or not neg_dir.exists():
        raise FileNotFoundError(f"Expected positive/ and negative/ folders under {dataset_root}")

    wavs_pos = sorted([p for p in pos_dir.iterdir() if p.suffix.lower() == ".wav"])
    wavs_neg = sorted([p for p in neg_dir.iterdir() if p.suffix.lower() == ".wav"])
    if not wavs_pos or not wavs_neg:
        raise ValueError("Need at least one .wav file in both positive/ and negative/")

    features: list[np.ndarray] = []
    labels: list[int] = []

    # Positive folder clips contain trigger word.
    for p in wavs_pos:
        signal, _ = read_wav_mono(p)
        features.append(frame_energy_features(signal, num_frames=num_frames))
        labels.append(1)

    # Negative folder clips do not contain trigger word.
    for p in wavs_neg:
        signal, _ = read_wav_mono(p)
        features.append(frame_energy_features(signal, num_frames=num_frames))
        labels.append(0)

    x = np.array(features, dtype=np.float32).T
    y = np.array(labels, dtype=np.float32).reshape(1, -1)
    return x, y


def main() -> None:
    """CLI entry point for training and optional query-time detection."""

    parser = argparse.ArgumentParser(description="Trigger-word detection baseline")
    parser.add_argument("--data", type=str, required=True, help="Dataset root containing positive/ and negative/")
    parser.add_argument("--query", type=str, default="", help="Optional query wav for detection")
    parser.add_argument("--frames", type=int, default=40, help="Number of frame-energy features")
    parser.add_argument("--iters", type=int, default=3000, help="Training iterations")
    parser.add_argument("--lr", type=float, default=0.05, help="Learning rate")
    parser.add_argument("--threshold", type=float, default=0.5, help="Trigger decision threshold")
    args = parser.parse_args()

    x, y = load_dataset(Path(args.data), num_frames=args.frames)
    model = train_logistic_regression(x, y, learning_rate=args.lr, num_iterations=args.iters)

    # Training-set quick metric.
    probs = sigmoid(model.w.T @ x + model.b)
    preds = (probs > 0.5).astype(int)
    train_acc = 100.0 - np.mean(np.abs(preds - y)) * 100.0
    print(f"Training accuracy: {train_acc:.2f}%")

    if args.query:
        # Inference for one query clip.
        query_signal, _ = read_wav_mono(Path(args.query))
        query_x = frame_energy_features(query_signal, num_frames=args.frames).reshape(-1, 1)
        prob = predict_probability(model, query_x)
        verdict = "TRIGGER DETECTED" if prob >= args.threshold else "NO TRIGGER"
        print(f"Query probability={prob:.4f} -> {verdict} (threshold={args.threshold:.2f})")


if __name__ == "__main__":
    main()
