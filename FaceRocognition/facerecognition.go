package main

// Cat recognition with logistic regression in Go.
//
// This file mirrors the Week 2 style binary classifier pipeline:
// 1) Load train/test data from HDF5 files.
// 2) Flatten and normalize image data.
// 3) Train logistic regression with gradient descent.
// 4) Predict labels and report accuracy.
//
// Expected files in the working directory:
// - train_catvnoncat.h5
// - test_catvnoncat.h5
//
// Dependency:
//   go get github.com/sbinet/go-hdf5
//
// Note:
// github.com/sbinet/go-hdf5 requires HDF5 libraries on your machine.

import (
	"fmt"
	"log"
	"math"
	"os"

	hdf5 "github.com/sbinet/go-hdf5"
)

// Dataset stores preprocessed train and test splits.
// X matrices use shape (numFeatures, numExamples) to match the math formulation.
type Dataset struct {
	// Feature matrices are arranged as (numFeatures, numExamples).
	TrainX [][]float64
	// Labels are binary: cat=1, non-cat=0.
	TrainY []float64
	TestX  [][]float64
	TestY  []float64
}

// showFlattenDemo prints a tiny 2x2x3 example so flattening is easy to visualize.
func showFlattenDemo() {
	// A single image with shape [2][2][3] (2 rows, 2 cols, RGB channels).
	tinyImage := [2][2][3]uint8{
		{{10, 20, 30}, {40, 50, 60}},
		{{70, 80, 90}, {100, 110, 120}},
	}

	flattened := make([]uint8, 0, 12)
	for row := 0; row < 2; row++ {
		for col := 0; col < 2; col++ {
			for ch := 0; ch < 3; ch++ {
				flattened = append(flattened, tinyImage[row][col][ch])
			}
		}
	}

	fmt.Println("\nFlatten Demo (single 2x2x3 image):")
	fmt.Println("Original shape: (2, 2, 3)")
	fmt.Printf("Original values: %v\n", tinyImage)
	fmt.Printf("Flattened shape: (%d,)\n", len(flattened))
	fmt.Printf("Flattened values: %v\n", flattened)
	fmt.Println("Each number in the flattened vector is one pixel-channel value.\n")
}

// readUint8Dataset reads a uint8 dataset from HDF5 and returns its flat data + shape.
func readUint8Dataset(file *hdf5.File, datasetName string) ([]uint8, []uint, error) {
	ds, err := file.OpenDataset(datasetName)
	if err != nil {
		return nil, nil, fmt.Errorf("open dataset %q: %w", datasetName, err)
	}
	defer ds.Close()

	space := ds.Space()
	defer space.Close()

	dims, _, err := space.SimpleExtentDims()
	if err != nil {
		return nil, nil, fmt.Errorf("read dims for %q: %w", datasetName, err)
	}

	total := 1
	for _, d := range dims {
		total *= int(d)
	}

	data := make([]uint8, total)
	if err := ds.Read(&data); err != nil {
		return nil, nil, fmt.Errorf("read data for %q: %w", datasetName, err)
	}

	return data, dims, nil
}

// flattenAndNormalize converts image tensor data [m, h, w, c] into
// a feature matrix with shape (h*w*c, m), scaling pixel values to [0, 1].
func flattenAndNormalize(raw []uint8, dims []uint) ([][]float64, error) {
	if len(dims) < 2 {
		return nil, fmt.Errorf("expected image tensor with at least 2 dims, got %v", dims)
	}

	m := int(dims[0])
	featureCount := 1
	for i := 1; i < len(dims); i++ {
		featureCount *= int(dims[i])
	}

	x := make([][]float64, featureCount)
	for f := range x {
		x[f] = make([]float64, m)
	}

	for ex := 0; ex < m; ex++ {
		offset := ex * featureCount
		for f := 0; f < featureCount; f++ {
			x[f][ex] = float64(raw[offset+f]) / 255.0
		}
	}

	return x, nil
}

// loadLabels converts label tensor [m] into []float64.
func loadLabels(raw []uint8, dims []uint) ([]float64, error) {
	if len(dims) != 1 {
		return nil, fmt.Errorf("expected label dims [m], got %v", dims)
	}
	m := int(dims[0])
	if len(raw) != m {
		return nil, fmt.Errorf("label length mismatch: len(raw)=%d dims=%v", len(raw), dims)
	}

	y := make([]float64, m)
	for i := 0; i < m; i++ {
		y[i] = float64(raw[i])
	}
	return y, nil
}

// loadDataset loads and preprocesses cat-vs-non-cat HDF5 files.
func loadDataset(trainPath, testPath string) (Dataset, error) {
	trainFile, err := hdf5.OpenFile(trainPath, hdf5.F_ACC_RDONLY)
	if err != nil {
		return Dataset{}, fmt.Errorf("open train file: %w", err)
	}
	defer trainFile.Close()

	testFile, err := hdf5.OpenFile(testPath, hdf5.F_ACC_RDONLY)
	if err != nil {
		return Dataset{}, fmt.Errorf("open test file: %w", err)
	}
	defer testFile.Close()

	trainRawX, trainDimsX, err := readUint8Dataset(trainFile, "train_set_x")
	if err != nil {
		return Dataset{}, err
	}
	trainRawY, trainDimsY, err := readUint8Dataset(trainFile, "train_set_y")
	if err != nil {
		return Dataset{}, err
	}
	testRawX, testDimsX, err := readUint8Dataset(testFile, "test_set_x")
	if err != nil {
		return Dataset{}, err
	}
	testRawY, testDimsY, err := readUint8Dataset(testFile, "test_set_y")
	if err != nil {
		return Dataset{}, err
	}

	trainX, err := flattenAndNormalize(trainRawX, trainDimsX)
	if err != nil {
		return Dataset{}, err
	}
	trainY, err := loadLabels(trainRawY, trainDimsY)
	if err != nil {
		return Dataset{}, err
	}
	testX, err := flattenAndNormalize(testRawX, testDimsX)
	if err != nil {
		return Dataset{}, err
	}
	testY, err := loadLabels(testRawY, testDimsY)
	if err != nil {
		return Dataset{}, err
	}

	return Dataset{
		TrainX: trainX,
		TrainY: trainY,
		TestX:  testX,
		TestY:  testY,
	}, nil
}

// sigmoid maps a raw linear score into probability.
func sigmoid(z float64) float64 {
	return 1.0 / (1.0 + math.Exp(-z))
}

// initializeWithZeros creates initial parameters for logistic regression.
func initializeWithZeros(dimension int) ([]float64, float64) {
	w := make([]float64, dimension)
	b := 0.0
	return w, b
}

// propagate computes forward cost and backward gradients for one step.
func propagate(w []float64, b float64, x [][]float64, y []float64) ([]float64, float64, float64) {
	m := len(y)
	dim := len(w)

	dw := make([]float64, dim)
	db := 0.0
	cost := 0.0

	for j := 0; j < m; j++ {
		// Compute linear score for one example.
		z := b
		for i := 0; i < dim; i++ {
			z += w[i] * x[i][j]
		}
		a := sigmoid(z)

		// Add epsilon to prevent log(0).
		cost += y[j]*math.Log(a+1e-12) + (1.0-y[j])*math.Log(1.0-a+1e-12)

		dz := a - y[j]
		// Accumulate weight gradients feature-wise.
		for i := 0; i < dim; i++ {
			dw[i] += x[i][j] * dz
		}
		db += dz
	}

	invM := 1.0 / float64(m)
	// Average gradients over all examples.
	cost = -invM * cost
	for i := 0; i < dim; i++ {
		dw[i] *= invM
	}
	db *= invM

	return dw, db, cost
}

// optimize runs gradient descent for the specified number of iterations.
func optimize(
	w []float64,
	b float64,
	x [][]float64,
	y []float64,
	numIterations int,
	learningRate float64,
	printCost bool,
) ([]float64, float64, []float64) {
	costs := make([]float64, 0, numIterations/100+1)

	for iter := 0; iter < numIterations; iter++ {
		// Forward+backward pass.
		dw, db, cost := propagate(w, b, x, y)

		// Gradient descent parameter update.
		for i := range w {
			w[i] -= learningRate * dw[i]
		}
		b -= learningRate * db

		if iter%100 == 0 {
			costs = append(costs, cost)
			if printCost {
				fmt.Printf("Cost after iteration %d: %.6f\n", iter, cost)
			}
		}
	}

	return w, b, costs
}

// predict applies the learned model and returns class predictions in {0,1}.
func predict(w []float64, b float64, x [][]float64) []float64 {
	m := len(x[0])
	dim := len(w)
	pred := make([]float64, m)

	for j := 0; j < m; j++ {
		// Probability for one example.
		z := b
		for i := 0; i < dim; i++ {
			z += w[i] * x[i][j]
		}
		if sigmoid(z) > 0.5 {
			pred[j] = 1.0
		} else {
			pred[j] = 0.0
		}
	}

	return pred
}

// accuracy returns percentage of correct predictions.
func accuracy(pred, y []float64) float64 {
	m := len(y)
	wrong := 0
	for i := 0; i < m; i++ {
		if pred[i] != y[i] {
			wrong++
		}
	}
	return 100.0 - (float64(wrong)/float64(m))*100.0
}

// model trains logistic regression and reports train/test accuracy.
func model(
	trainX [][]float64,
	trainY []float64,
	testX [][]float64,
	testY []float64,
	numIterations int,
	learningRate float64,
	printCost bool,
) (float64, float64) {
	// Initialize -> optimize -> evaluate.
	w, b := initializeWithZeros(len(trainX))
	w, b, _ = optimize(w, b, trainX, trainY, numIterations, learningRate, printCost)

	trainPred := predict(w, b, trainX)
	testPred := predict(w, b, testX)

	return accuracy(trainPred, trainY), accuracy(testPred, testY)
}

func main() {
	showFlattenDemo()

	trainPath := "train_catvnoncat.h5"
	testPath := "test_catvnoncat.h5"

	if _, err := os.Stat(trainPath); err != nil {
		log.Fatalf("missing dataset file: %s", trainPath)
	}
	if _, err := os.Stat(testPath); err != nil {
		log.Fatalf("missing dataset file: %s", testPath)
	}

	dataset, err := loadDataset(trainPath, testPath)
	if err != nil {
		log.Fatalf("failed to load dataset: %v", err)
	}

	trainAcc, testAcc := model(
		dataset.TrainX,
		dataset.TrainY,
		dataset.TestX,
		dataset.TestY,
		2000,
		0.005,
		true,
	)

	fmt.Printf("Train accuracy: %.2f%%\n", trainAcc)
	fmt.Printf("Test accuracy: %.2f%%\n", testAcc)
}
