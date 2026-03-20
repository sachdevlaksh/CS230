from __future__ import annotations

"""Cat recognition with logistic regression.

This script mirrors the classic Week 2 binary classification exercise (cat vs non-cat)
from Stanford-style introductory deep learning workflows:

1. Load image data from HDF5 files.
2. Flatten each image into a vector and normalize pixel values.
3. Train a logistic regression classifier with gradient descent.
4. Predict labels for train and test sets.
5. Report training and testing accuracy.

Expected dataset files (in the same folder as this script):
- train_catvnoncat.h5
- test_catvnoncat.h5
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
	import h5py
except ImportError:  # pragma: no cover - handled at runtime for missing dependency
	h5py = None


@dataclass
class Dataset:
	"""Container for preprocessed train/test splits.

	Attributes:
		train_x: Training feature matrix of shape (num_features, m_train).
		train_y: Training labels of shape (1, m_train), values in {0, 1}.
		test_x: Test feature matrix of shape (num_features, m_test).
		test_y: Test labels of shape (1, m_test), values in {0, 1}.
		classes: Original class-name mapping loaded from the dataset.
	"""

	train_x: np.ndarray
	train_y: np.ndarray
	test_x: np.ndarray
	test_y: np.ndarray
	classes: np.ndarray


def show_flatten_demo() -> None:
	"""Print a tiny example showing how image data is flattened.

	Example uses one RGB image of shape (2, 2, 3):
	- 2 rows, 2 columns, 3 color channels (R, G, B)
	- Flattening converts it into a vector of length 12.
	"""

	tiny_image = np.array(
		[
			[[10, 20, 30], [40, 50, 60]],
			[[70, 80, 90], [100, 110, 120]],
		],
		dtype=np.uint8,
	)

	flattened = tiny_image.reshape(-1)

	print("\\nFlatten Demo (single 2x2x3 image):")
	print(f"Original shape: {tiny_image.shape}")
	print(tiny_image)
	print(f"Flattened shape: {flattened.shape}")
	print(flattened)
	print("Each number in the flattened vector is one pixel-channel value.\\n")


def load_dataset(train_path: str | Path, test_path: str | Path) -> Dataset:
	"""Load cat/non-cat HDF5 files and convert them to model-ready arrays.

	What this function does:
	- Reads raw image arrays and labels from the provided HDF5 files.
	- Reshapes each image from (height, width, channels) into a single feature vector.
	- Transposes data into the convention used in many ML courses:
	  (num_features, number_of_examples).
	- Normalizes pixel intensities from [0, 255] to [0, 1].

	Args:
		train_path: Path to train_catvnoncat.h5.
		test_path: Path to test_catvnoncat.h5.

	Returns:
		A Dataset object with processed train/test features and labels.
	"""

	if h5py is None:
		raise ImportError(
			"h5py is required to load the cat/non-cat dataset. Install it with 'pip install h5py'."
		)

	with h5py.File(train_path, "r") as train_file, h5py.File(test_path, "r") as test_file:
		train_set_x_orig = np.array(train_file["train_set_x"][:])
		train_set_y_orig = np.array(train_file["train_set_y"][:])
		test_set_x_orig = np.array(test_file["test_set_x"][:])
		test_set_y_orig = np.array(test_file["test_set_y"][:])
		classes = np.array(test_file["list_classes"][:])

	# Flatten each image and scale raw pixel values to [0, 1].
	train_x = train_set_x_orig.reshape(train_set_x_orig.shape[0], -1).T / 255.0
	test_x = test_set_x_orig.reshape(test_set_x_orig.shape[0], -1).T / 255.0
	train_y = train_set_y_orig.reshape(1, -1)
	test_y = test_set_y_orig.reshape(1, -1)

	return Dataset(train_x=train_x, train_y=train_y, test_x=test_x, test_y=test_y, classes=classes)


def sigmoid(z: np.ndarray) -> np.ndarray:
	"""Apply sigmoid activation element-wise.

	For logistic regression, sigmoid converts linear scores to probabilities:
		sigma(z) = 1 / (1 + e^(-z))
	"""

	return 1.0 / (1.0 + np.exp(-z))


def initialize_with_zeros(dimension: int) -> tuple[np.ndarray, float]:
	"""Initialize model parameters to zero.

	Args:
		dimension: Number of input features.

	Returns:
		Tuple (weights, bias), where weights has shape (dimension, 1).
	"""

	weights = np.zeros((dimension, 1))
	bias = 0.0
	return weights, bias


def propagate(
	weights: np.ndarray, bias: float, features: np.ndarray, labels: np.ndarray
) -> tuple[dict[str, np.ndarray | float], float]:
	"""Run forward + backward propagation for one optimization step.

	Forward pass:
	- Compute predictions (probabilities) with sigmoid(w^T x + b).
	- Compute binary cross-entropy cost.

	Backward pass:
	- Compute gradients dw and db with respect to the cost.

	Args:
		weights: Current weights (num_features, 1).
		bias: Current scalar bias.
		features: Input matrix (num_features, m).
		labels: True labels (1, m).

	Returns:
		(gradients, cost) where gradients contains keys "dw" and "db".
	"""

	sample_count = features.shape[1]

	activations = sigmoid(weights.T @ features + bias)
	# Small epsilon avoids log(0) without changing training behavior significantly.
	cost = -(1.0 / sample_count) * np.sum(
		labels * np.log(activations + 1e-12) + (1.0 - labels) * np.log(1.0 - activations + 1e-12)
	)

	dw = (1.0 / sample_count) * (features @ (activations - labels).T)
	db = (1.0 / sample_count) * np.sum(activations - labels)

	gradients = {"dw": dw, "db": db}
	return gradients, float(np.squeeze(cost))


def optimize(
	weights: np.ndarray,
	bias: float,
	features: np.ndarray,
	labels: np.ndarray,
	num_iterations: int,
	learning_rate: float,
	print_cost: bool = False,
) -> tuple[dict[str, np.ndarray | float], dict[str, np.ndarray | float], list[float]]:
	"""Optimize parameters using gradient descent.

	At each iteration:
	- Compute current gradients and cost via propagate().
	- Update weights and bias in the negative gradient direction.
	- Optionally track/print cost every 100 iterations.

	Returns:
		parameters: Final learned parameters {"w", "b"}.
		gradients: Most recent gradients {"dw", "db"}.
		costs: Cost history sampled every 100 iterations.
	"""

	costs: list[float] = []

	for iteration in range(num_iterations):
		gradients, cost = propagate(weights, bias, features, labels)

		weights = weights - learning_rate * gradients["dw"]
		bias = bias - learning_rate * gradients["db"]

		if iteration % 100 == 0:
			costs.append(cost)
			if print_cost:
				print(f"Cost after iteration {iteration}: {cost:.6f}")

	parameters = {"w": weights, "b": bias}
	return parameters, gradients, costs


def predict(weights: np.ndarray, bias: float, features: np.ndarray) -> np.ndarray:
	"""Predict binary labels for a set of examples.

	Computes probabilities with sigmoid and applies a 0.5 threshold:
	- probability > 0.5 -> class 1 (cat)
	- probability <= 0.5 -> class 0 (non-cat)
	"""

	probabilities = sigmoid(weights.T @ features + bias)
	return (probabilities > 0.5).astype(int)


def model(
	train_x: np.ndarray,
	train_y: np.ndarray,
	test_x: np.ndarray,
	test_y: np.ndarray,
	num_iterations: int = 2000,
	learning_rate: float = 0.005,
	print_cost: bool = False,
) -> dict[str, np.ndarray | float | list[float]]:
	"""Train and evaluate logistic regression for cat recognition.

	This is the high-level orchestration function that:
	- Initializes parameters.
	- Trains with gradient descent.
	- Generates train/test predictions.
	- Computes train/test accuracy.

	Args:
		train_x, train_y: Preprocessed training features and labels.
		test_x, test_y: Preprocessed testing features and labels.
		num_iterations: Number of gradient descent steps.
		learning_rate: Step size used for updates.
		print_cost: Whether to print cost progress during training.

	Returns:
		A dictionary containing learned parameters, predictions, costs, gradients,
		and summary metrics such as train/test accuracy.
	"""

	weights, bias = initialize_with_zeros(train_x.shape[0])
	parameters, gradients, costs = optimize(
		weights,
		bias,
		train_x,
		train_y,
		num_iterations=num_iterations,
		learning_rate=learning_rate,
		print_cost=print_cost,
	)

	trained_weights = parameters["w"]
	trained_bias = parameters["b"]
	train_predictions = predict(trained_weights, trained_bias, train_x)
	test_predictions = predict(trained_weights, trained_bias, test_x)

	train_accuracy = 100.0 - np.mean(np.abs(train_predictions - train_y)) * 100.0
	test_accuracy = 100.0 - np.mean(np.abs(test_predictions - test_y)) * 100.0

	return {
		"costs": costs,
		"Y_prediction_test": test_predictions,
		"Y_prediction_train": train_predictions,
		"w": trained_weights,
		"b": trained_bias,
		"learning_rate": learning_rate,
		"num_iterations": num_iterations,
		"train_accuracy": train_accuracy,
		"test_accuracy": test_accuracy,
		"dw": gradients["dw"],
		"db": gradients["db"],
	}


def main() -> None:
	"""Run training using dataset files expected in the script directory.

	This entry point makes the script executable from the command line:
	- Validates dataset file presence.
	- Loads and preprocesses data.
	- Trains logistic regression.
	- Prints train and test accuracy.
	"""

	show_flatten_demo()

	base_dir = Path(__file__).resolve().parent
	train_path = base_dir / "train_catvnoncat.h5"
	test_path = base_dir / "test_catvnoncat.h5"

	if not train_path.exists() or not test_path.exists():
		print("Dataset files not found.")
		print(f"Expected: {train_path.name} and {test_path.name} in {base_dir}")
		return

	dataset = load_dataset(train_path, test_path)
	results = model(
		dataset.train_x,
		dataset.train_y,
		dataset.test_x,
		dataset.test_y,
		num_iterations=2000,
		learning_rate=0.005,
		print_cost=True,
	)

	print(f"Train accuracy: {results['train_accuracy']:.2f}%")
	print(f"Test accuracy: {results['test_accuracy']:.2f}%")


if __name__ == "__main__":
	main()