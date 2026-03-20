package main

import (
	"math"
	"path/filepath"
	"reflect"
	"testing"

	hdf5 "github.com/sbinet/go-hdf5"
)

func nearlyEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func writeUint8Dataset(t *testing.T, file *hdf5.File, name string, dims []uint, data []uint8) {
	t.Helper()

	total := 1
	for _, d := range dims {
		total *= int(d)
	}
	if len(data) != total {
		t.Fatalf("dataset %s length mismatch: got=%d want=%d", name, len(data), total)
	}

	space, err := hdf5.CreateSimpleDataspace(dims, nil)
	if err != nil {
		t.Fatalf("create dataspace for %s: %v", name, err)
	}
	defer space.Close()

	dtype, err := hdf5.NewDataTypeFromType(reflect.TypeOf(uint8(0)))
	if err != nil {
		t.Fatalf("create datatype for %s: %v", name, err)
	}
	defer dtype.Close()

	ds, err := file.CreateDataset(name, dtype, space)
	if err != nil {
		t.Fatalf("create dataset %s: %v", name, err)
	}
	defer ds.Close()

	if err := ds.Write(&data); err != nil {
		t.Fatalf("write dataset %s: %v", name, err)
	}
}

func createMiniH5(t *testing.T, path string, xData []uint8, xDims []uint, yData []uint8, yDims []uint) {
	t.Helper()

	f, err := hdf5.CreateFile(path, hdf5.F_ACC_TRUNC)
	if err != nil {
		t.Fatalf("create h5 file %s: %v", path, err)
	}
	defer f.Close()

	writeUint8Dataset(t, f, "train_set_x", xDims, xData)
	writeUint8Dataset(t, f, "train_set_y", yDims, yData)
	writeUint8Dataset(t, f, "test_set_x", xDims, xData)
	writeUint8Dataset(t, f, "test_set_y", yDims, yData)
}

func createTrainTestH5(t *testing.T, trainPath, testPath string) {
	t.Helper()

	trainFile, err := hdf5.CreateFile(trainPath, hdf5.F_ACC_TRUNC)
	if err != nil {
		t.Fatalf("create train file: %v", err)
	}
	writeUint8Dataset(t, trainFile, "train_set_x", []uint{2, 2}, []uint8{0, 255, 128, 64})
	writeUint8Dataset(t, trainFile, "train_set_y", []uint{2}, []uint8{0, 1})
	if err := trainFile.Close(); err != nil {
		t.Fatalf("close train file: %v", err)
	}

	testFile, err := hdf5.CreateFile(testPath, hdf5.F_ACC_TRUNC)
	if err != nil {
		t.Fatalf("create test file: %v", err)
	}
	writeUint8Dataset(t, testFile, "test_set_x", []uint{2, 2}, []uint8{64, 32, 255, 0})
	writeUint8Dataset(t, testFile, "test_set_y", []uint{2}, []uint8{1, 0})
	if err := testFile.Close(); err != nil {
		t.Fatalf("close test file: %v", err)
	}
}

func TestShowFlattenDemo(t *testing.T) {
	showFlattenDemo()
}

func TestReadUint8Dataset(t *testing.T) {
	tmpDir := t.TempDir()
	filePath := filepath.Join(tmpDir, "single.h5")

	file, err := hdf5.CreateFile(filePath, hdf5.F_ACC_TRUNC)
	if err != nil {
		t.Fatalf("create file: %v", err)
	}
	writeUint8Dataset(t, file, "sample", []uint{2, 3}, []uint8{1, 2, 3, 4, 5, 6})
	if err := file.Close(); err != nil {
		t.Fatalf("close file after write: %v", err)
	}

	readFile, err := hdf5.OpenFile(filePath, hdf5.F_ACC_RDONLY)
	if err != nil {
		t.Fatalf("open file: %v", err)
	}
	defer readFile.Close()

	data, dims, err := readUint8Dataset(readFile, "sample")
	if err != nil {
		t.Fatalf("readUint8Dataset returned error: %v", err)
	}

	if !reflect.DeepEqual(dims, []uint{2, 3}) {
		t.Fatalf("dims mismatch: got=%v want=%v", dims, []uint{2, 3})
	}
	if !reflect.DeepEqual(data, []uint8{1, 2, 3, 4, 5, 6}) {
		t.Fatalf("data mismatch: got=%v want=%v", data, []uint8{1, 2, 3, 4, 5, 6})
	}
}

func TestFlattenAndNormalize(t *testing.T) {
	raw := []uint8{0, 255, 128, 64}
	dims := []uint{2, 2}

	x, err := flattenAndNormalize(raw, dims)
	if err != nil {
		t.Fatalf("flattenAndNormalize error: %v", err)
	}

	if len(x) != 2 || len(x[0]) != 2 {
		t.Fatalf("unexpected shape: got=(%d,%d) want=(2,2)", len(x), len(x[0]))
	}

	if !nearlyEqual(x[0][0], 0.0, 1e-12) || !nearlyEqual(x[1][0], 1.0, 1e-12) {
		t.Fatalf("example 0 values mismatch: got=%v,%v", x[0][0], x[1][0])
	}
	if !nearlyEqual(x[0][1], 128.0/255.0, 1e-12) || !nearlyEqual(x[1][1], 64.0/255.0, 1e-12) {
		t.Fatalf("example 1 values mismatch: got=%v,%v", x[0][1], x[1][1])
	}
}

func TestLoadLabels(t *testing.T) {
	y, err := loadLabels([]uint8{0, 1, 1}, []uint{3})
	if err != nil {
		t.Fatalf("loadLabels error: %v", err)
	}
	if !reflect.DeepEqual(y, []float64{0, 1, 1}) {
		t.Fatalf("labels mismatch: got=%v want=%v", y, []float64{0, 1, 1})
	}
}

func TestLoadLabelsErrors(t *testing.T) {
	if _, err := loadLabels([]uint8{1, 0}, []uint{1, 2}); err == nil {
		t.Fatal("expected error for invalid dims")
	}
	if _, err := loadLabels([]uint8{1, 0}, []uint{3}); err == nil {
		t.Fatal("expected error for mismatched label length")
	}
}

func TestLoadDataset(t *testing.T) {
	tmpDir := t.TempDir()
	trainPath := filepath.Join(tmpDir, "train.h5")
	testPath := filepath.Join(tmpDir, "test.h5")
	createTrainTestH5(t, trainPath, testPath)

	ds, err := loadDataset(trainPath, testPath)
	if err != nil {
		t.Fatalf("loadDataset error: %v", err)
	}

	if len(ds.TrainX) != 2 || len(ds.TrainX[0]) != 2 {
		t.Fatalf("unexpected train X shape: (%d, %d)", len(ds.TrainX), len(ds.TrainX[0]))
	}
	if len(ds.TestX) != 2 || len(ds.TestX[0]) != 2 {
		t.Fatalf("unexpected test X shape: (%d, %d)", len(ds.TestX), len(ds.TestX[0]))
	}
	if !reflect.DeepEqual(ds.TrainY, []float64{0, 1}) {
		t.Fatalf("unexpected train labels: %v", ds.TrainY)
	}
	if !reflect.DeepEqual(ds.TestY, []float64{1, 0}) {
		t.Fatalf("unexpected test labels: %v", ds.TestY)
	}
}

func TestSigmoid(t *testing.T) {
	if !nearlyEqual(sigmoid(0), 0.5, 1e-12) {
		t.Fatalf("sigmoid(0) expected 0.5, got %v", sigmoid(0))
	}
	if !nearlyEqual(sigmoid(2), 0.8807970779, 1e-9) {
		t.Fatalf("sigmoid(2) mismatch: got %v", sigmoid(2))
	}
}

func TestInitializeWithZeros(t *testing.T) {
	w, b := initializeWithZeros(3)
	if len(w) != 3 {
		t.Fatalf("weights length mismatch: got=%d want=3", len(w))
	}
	for i := range w {
		if w[i] != 0 {
			t.Fatalf("weights should be zero, got w[%d]=%v", i, w[i])
		}
	}
	if b != 0 {
		t.Fatalf("bias should be zero, got=%v", b)
	}
}

func TestPropagate(t *testing.T) {
	w := []float64{0, 0}
	b := 0.0
	x := [][]float64{{1, 2}, {3, 4}}
	y := []float64{1, 0}

	dw, db, cost := propagate(w, b, x, y)

	if !nearlyEqual(cost, 0.6931471805599453, 1e-9) {
		t.Fatalf("cost mismatch: got=%v", cost)
	}
	if !nearlyEqual(dw[0], 0.25, 1e-12) || !nearlyEqual(dw[1], 0.25, 1e-12) {
		t.Fatalf("dw mismatch: got=%v", dw)
	}
	if !nearlyEqual(db, 0.0, 1e-12) {
		t.Fatalf("db mismatch: got=%v", db)
	}
}

func TestOptimize(t *testing.T) {
	w, b := initializeWithZeros(2)
	x := [][]float64{{0, 1, 2, 3}, {0, 1, 2, 3}}
	y := []float64{0, 0, 1, 1}

	_, _, costs := optimize(w, b, x, y, 500, 0.1, false)
	if len(costs) < 2 {
		t.Fatalf("expected at least 2 logged costs, got %d", len(costs))
	}
	if costs[len(costs)-1] >= costs[0] {
		t.Fatalf("cost did not decrease: first=%v last=%v", costs[0], costs[len(costs)-1])
	}
}

func TestPredict(t *testing.T) {
	w := []float64{1, 1}
	b := -1.5
	x := [][]float64{{0, 1, 2}, {0, 1, 2}}

	pred := predict(w, b, x)
	want := []float64{0, 1, 1}
	if !reflect.DeepEqual(pred, want) {
		t.Fatalf("prediction mismatch: got=%v want=%v", pred, want)
	}
}

func TestAccuracy(t *testing.T) {
	pred := []float64{1, 0, 1, 1}
	y := []float64{1, 1, 1, 0}
	acc := accuracy(pred, y)
	if !nearlyEqual(acc, 50.0, 1e-12) {
		t.Fatalf("accuracy mismatch: got=%v want=50", acc)
	}
}

func TestModel(t *testing.T) {
	trainX := [][]float64{{0, 1, 2, 3}, {0, 1, 2, 3}}
	trainY := []float64{0, 0, 1, 1}
	testX := [][]float64{{0.5, 2.5}, {0.5, 2.5}}
	testY := []float64{0, 1}

	trainAcc, testAcc := model(trainX, trainY, testX, testY, 1000, 0.1, false)
	if trainAcc < 99.0 {
		t.Fatalf("unexpectedly low train accuracy: %v", trainAcc)
	}
	if testAcc < 99.0 {
		t.Fatalf("unexpectedly low test accuracy: %v", testAcc)
	}
}
