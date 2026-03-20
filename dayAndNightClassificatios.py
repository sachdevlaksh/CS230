from __future__ import annotations

"""Day vs Night image classification using a small neural network.

This script follows a CS230-style learning flow:
1. Load and preprocess image data.
2. Build a 2-layer neural network (ReLU hidden layer + sigmoid output).
3. Train with gradient descent.
4. Evaluate train/test accuracy.

Expected dataset layout:
dataset_root/
  day/
	image1.jpg
	image2.jpg
	...
  night/
	image1.jpg
	image2.jpg
	...
"""

import argparse
from pathlib import Path

import numpy as np

try:
	from PIL import Image
except ImportError as exc:
	raise ImportError(
		"Pillow is required for image loading. Install it with 'pip install pillow'."
	) from exc


def sigmoid(z: np.ndarray) -> np.ndarray:
	"""Convert logits to probabilities in [0, 1]."""

	return 1.0 / (1.0 + np.exp(-z))


def relu(z: np.ndarray) -> np.ndarray:
	"""Hidden-layer activation: keep positives, zero-out negatives."""

	return np.maximum(0.0, z)


def initialize_parameters(n_x: int, n_h: int, n_y: int) -> dict[str, np.ndarray]:
	"""Initialize weights/biases for a 2-layer neural network."""

	# He-style initialization helps hidden layer training compared to zeros.
	w1 = np.random.randn(n_h, n_x) * np.sqrt(2.0 / n_x)
	b1 = np.zeros((n_h, 1))
	w2 = np.random.randn(n_y, n_h) * np.sqrt(2.0 / n_h)
	b2 = np.zeros((n_y, 1))
	return {"W1": w1, "b1": b1, "W2": w2, "b2": b2}


def forward_propagation(
	x: np.ndarray, parameters: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
	"""Run one full forward pass: input -> ReLU hidden -> sigmoid output."""

	w1, b1, w2, b2 = (
		parameters["W1"],
		parameters["b1"],
		parameters["W2"],
		parameters["b2"],
	)
	z1 = w1 @ x + b1
	a1 = relu(z1)
	z2 = w2 @ a1 + b2
	a2 = sigmoid(z2)
	cache = {"Z1": z1, "A1": a1, "Z2": z2, "A2": a2}
	return a2, cache


def compute_cost(a2: np.ndarray, y: np.ndarray) -> float:
	"""Compute binary cross-entropy loss for predicted probabilities."""

	m = y.shape[1]
	eps = 1e-12
	cost = -(1.0 / m) * np.sum(y * np.log(a2 + eps) + (1.0 - y) * np.log(1.0 - a2 + eps))
	return float(np.squeeze(cost))


def backward_propagation(
	x: np.ndarray,
	y: np.ndarray,
	parameters: dict[str, np.ndarray],
	cache: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
	"""Compute gradients for both layers using backpropagation."""

	m = x.shape[1]
	w2 = parameters["W2"]
	a1, a2, z1 = cache["A1"], cache["A2"], cache["Z1"]

	dz2 = a2 - y
	dw2 = (1.0 / m) * (dz2 @ a1.T)
	db2 = (1.0 / m) * np.sum(dz2, axis=1, keepdims=True)

	da1 = w2.T @ dz2
	dz1 = da1 * (z1 > 0)
	dw1 = (1.0 / m) * (dz1 @ x.T)
	db1 = (1.0 / m) * np.sum(dz1, axis=1, keepdims=True)

	return {"dW1": dw1, "db1": db1, "dW2": dw2, "db2": db2}


def update_parameters(
	parameters: dict[str, np.ndarray], grads: dict[str, np.ndarray], learning_rate: float
) -> dict[str, np.ndarray]:
	"""Apply gradient descent update to all trainable parameters."""

	parameters["W1"] = parameters["W1"] - learning_rate * grads["dW1"]
	parameters["b1"] = parameters["b1"] - learning_rate * grads["db1"]
	parameters["W2"] = parameters["W2"] - learning_rate * grads["dW2"]
	parameters["b2"] = parameters["b2"] - learning_rate * grads["db2"]
	return parameters


def predict(x: np.ndarray, parameters: dict[str, np.ndarray]) -> np.ndarray:
	"""Predict labels by thresholding output probabilities at 0.5."""

	probs, _ = forward_propagation(x, parameters)
	return (probs > 0.5).astype(int)


def accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
	"""Compute classification accuracy percentage."""

	return 100.0 - np.mean(np.abs(y_pred - y_true)) * 100.0


def load_one_image(path: Path, image_size: tuple[int, int]) -> np.ndarray:
	"""Load one RGB image, resize, normalize, and flatten it into a feature vector."""

	image = Image.open(path).convert("RGB").resize(image_size)
	arr = np.asarray(image, dtype=np.float32) / 255.0
	return arr.reshape(-1)


def load_dataset_from_folders(
	dataset_root: Path,
	image_size: tuple[int, int],
	test_ratio: float,
	seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""Load day/night images from folders, build features/labels, shuffle, and split."""

	day_dir = dataset_root / "day"
	night_dir = dataset_root / "night"

	if not day_dir.exists() or not night_dir.exists():
		raise FileNotFoundError(
			"Expected 'day/' and 'night/' folders under dataset root: "
			f"{dataset_root}"
		)

	exts = {".jpg", ".jpeg", ".png", ".bmp"}
	day_files = [p for p in day_dir.iterdir() if p.suffix.lower() in exts]
	night_files = [p for p in night_dir.iterdir() if p.suffix.lower() in exts]

	if not day_files or not night_files:
		raise ValueError("Both day/ and night/ must contain at least one image.")

	features: list[np.ndarray] = []
	labels: list[int] = []

	for path in day_files:
		# Label day images as 1.
		features.append(load_one_image(path, image_size))
		labels.append(1)
	for path in night_files:
		# Label night images as 0.
		features.append(load_one_image(path, image_size))
		labels.append(0)

	x_all = np.array(features).T
	y_all = np.array(labels).reshape(1, -1)

	rng = np.random.default_rng(seed)
	indices = np.arange(x_all.shape[1])
	rng.shuffle(indices)

	x_all = x_all[:, indices]
	y_all = y_all[:, indices]

	m = x_all.shape[1]
	test_size = max(1, int(m * test_ratio))
	train_size = m - test_size
	if train_size < 1:
		raise ValueError("Not enough examples after split. Add more images or reduce test_ratio.")

	x_train = x_all[:, :train_size]
	y_train = y_all[:, :train_size]
	x_test = x_all[:, train_size:]
	y_test = y_all[:, train_size:]
	return x_train, y_train, x_test, y_test


def train_model(
	x_train: np.ndarray,
	y_train: np.ndarray,
	x_test: np.ndarray,
	y_test: np.ndarray,
	hidden_units: int = 32,
	num_iterations: int = 2000,
	learning_rate: float = 0.01,
	print_cost: bool = True,
) -> dict[str, np.ndarray | float | list[float]]:
	"""Train and evaluate the 2-layer network on day/night data."""

	n_x = x_train.shape[0]
	n_y = 1
	parameters = initialize_parameters(n_x, hidden_units, n_y)
	costs: list[float] = []

	for i in range(num_iterations):
		# Forward, loss, backward, then parameter update.
		a2, cache = forward_propagation(x_train, parameters)
		cost = compute_cost(a2, y_train)
		grads = backward_propagation(x_train, y_train, parameters, cache)
		parameters = update_parameters(parameters, grads, learning_rate)

		if i % 100 == 0:
			costs.append(cost)
			if print_cost:
				print(f"Cost after iteration {i}: {cost:.6f}")

	train_pred = predict(x_train, parameters)
	test_pred = predict(x_test, parameters)
	train_acc = accuracy(train_pred, y_train)
	test_acc = accuracy(test_pred, y_test)

	return {
		"parameters": parameters,
		"costs": costs,
		"train_accuracy": train_acc,
		"test_accuracy": test_acc,
	}


def main() -> None:
	"""CLI entry point for training the day/night classification model."""

	parser = argparse.ArgumentParser(description="Day vs Night classification with a small NN")
	parser.add_argument("--data", type=str, default="day_night_data", help="Dataset root path")
	parser.add_argument("--width", type=int, default=64, help="Resize width")
	parser.add_argument("--height", type=int, default=64, help="Resize height")
	parser.add_argument("--hidden", type=int, default=32, help="Hidden layer units")
	parser.add_argument("--iters", type=int, default=2000, help="Training iterations")
	parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
	parser.add_argument("--test-ratio", type=float, default=0.2, help="Test split ratio")
	parser.add_argument("--seed", type=int, default=42, help="Random seed")
	args = parser.parse_args()

	dataset_root = Path(args.data)
	x_train, y_train, x_test, y_test = load_dataset_from_folders(
		dataset_root=dataset_root,
		image_size=(args.width, args.height),
		test_ratio=args.test_ratio,
		seed=args.seed,
	)

	results = train_model(
		x_train=x_train,
		y_train=y_train,
		x_test=x_test,
		y_test=y_test,
		hidden_units=args.hidden,
		num_iterations=args.iters,
		learning_rate=args.lr,
		print_cost=True,
	)

	print(f"Train accuracy: {results['train_accuracy']:.2f}%")
	print(f"Test accuracy: {results['test_accuracy']:.2f}%")


if __name__ == "__main__":
	main()
