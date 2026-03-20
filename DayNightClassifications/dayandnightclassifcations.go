package main

import (
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"golang.org/x/image/draw"
)

type Dataset struct {
	// XTrain/XTest hold flattened normalized image vectors.
	XTrain [][]float64
	// YTrain/YTest hold binary labels: day=1, night=0.
	YTrain []float64
	XTest  [][]float64
	YTest  []float64
}

type Parameters struct {
	// Layer 1 (input -> hidden)
	W1 [][]float64
	b1 []float64
	// Layer 2 (hidden -> output)
	W2 []float64
	b2 float64
}

type Cache struct {
	// Cached forward values reused during backpropagation.
	Z1 []float64
	A1 []float64
	A2 float64
}

type Gradients struct {
	// Gradients matching each trainable parameter.
	dW1 [][]float64
	db1 []float64
	dW2 []float64
	db2 float64
}

// Sigmoid activation for output neuron (probability of "day").
func Sigmoid(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

// ReLU activation for hidden layer.
func relu(x float64) float64 {
	if x > 0 {
		return x
	}
	return 0
}

// Derivative of ReLU used in backpropagation.
func reluDerivative(x float64) float64 {
	if x > 0 {
		return 1
	}
	return 0
}

// makeMatrix allocates a rows x cols float64 matrix initialized to zero.
func makeMatrix(rows, cols int) [][]float64 {
	m := make([][]float64, rows)
	for i := range m {
		m[i] = make([]float64, cols)
	}
	return m
}

// initializeParameters creates randomized network parameters.
// He-style init helps hidden-layer training stability.
func initializeParameters(nX, nH int, seed int64) Parameters {
	rng := rand.New(rand.NewSource(seed))
	w1 := makeMatrix(nH, nX)
	b1 := make([]float64, nH)
	w2 := make([]float64, nH)

	// He-style init for hidden layer, small random values for output layer.
	scale1 := math.Sqrt(2.0 / float64(nX))
	scale2 := math.Sqrt(2.0 / float64(nH))
	for i := 0; i < nH; i++ {
		for j := 0; j < nX; j++ {
			w1[i][j] = rng.NormFloat64() * scale1
		}
		w2[i] = rng.NormFloat64() * scale2
	}

	return Parameters{W1: w1, b1: b1, W2: w2, b2: 0}
}

// forwardOne computes network output probability for one input example.
func forwardOne(x []float64, p *Parameters) Cache {
	nH := len(p.W1)
	z1 := make([]float64, nH)
	a1 := make([]float64, nH)

	for h := 0; h < nH; h++ {
		sum := p.b1[h]
		for j := 0; j < len(x); j++ {
			sum += p.W1[h][j] * x[j]
		}
		z1[h] = sum
		a1[h] = relu(sum)
	}

	z2 := p.b2
	for h := 0; h < nH; h++ {
		z2 += p.W2[h] * a1[h]
	}
	a2 := Sigmoid(z2)

	return Cache{Z1: z1, A1: a1, A2: a2}
}

// binaryCrossEntropyLoss computes BCE loss for binary classification.
func binaryCrossEntropyLoss(preds, labels []float64) float64 {
	eps := 1e-12
	m := float64(len(labels))
	loss := 0.0
	for i := 0; i < len(labels); i++ {
		y := labels[i]
		a := preds[i]
		loss += y*math.Log(a+eps) + (1.0-y)*math.Log(1.0-a+eps)
	}
	return -loss / m
}

// backwardBatch computes average gradients over a batch of examples.
func backwardBatch(xBatch [][]float64, yBatch []float64, p *Parameters, caches []Cache) Gradients {
	m := float64(len(yBatch))
	nH := len(p.W1)
	nX := len(p.W1[0])

	dW1 := makeMatrix(nH, nX)
	db1 := make([]float64, nH)
	dW2 := make([]float64, nH)
	db2 := 0.0

	for i := 0; i < len(yBatch); i++ {
		x := xBatch[i]
		y := yBatch[i]
		c := caches[i]

		dz2 := c.A2 - y
		for h := 0; h < nH; h++ {
			dW2[h] += dz2 * c.A1[h]
		}
		db2 += dz2

		for h := 0; h < nH; h++ {
			da1 := p.W2[h] * dz2
			dz1 := da1 * reluDerivative(c.Z1[h])
			db1[h] += dz1
			for j := 0; j < nX; j++ {
				dW1[h][j] += dz1 * x[j]
			}
		}
	}

	for h := 0; h < nH; h++ {
		dW2[h] /= m
		db1[h] /= m
		for j := 0; j < nX; j++ {
			dW1[h][j] /= m
		}
	}
	db2 /= m

	return Gradients{dW1: dW1, db1: db1, dW2: dW2, db2: db2}
}

// updateParameters applies one gradient descent update step.
func updateParameters(p *Parameters, g *Gradients, learningRate float64) {
	for h := 0; h < len(p.W1); h++ {
		for j := 0; j < len(p.W1[h]); j++ {
			p.W1[h][j] -= learningRate * g.dW1[h][j]
		}
		p.b1[h] -= learningRate * g.db1[h]
		p.W2[h] -= learningRate * g.dW2[h]
	}
	p.b2 -= learningRate * g.db2
}

// predictOne returns binary prediction for one example.
func predictOne(x []float64, p *Parameters) float64 {
	cache := forwardOne(x, p)
	if cache.A2 > 0.5 {
		return 1
	}
	return 0
}

// Accuracy computes percentage of correct predictions.
func Accuracy(xSet [][]float64, ySet []float64, p *Parameters) float64 {
	if len(ySet) == 0 {
		return 0
	}
	correct := 0
	for i := 0; i < len(ySet); i++ {
		if predictOne(xSet[i], p) == ySet[i] {
			correct++
		}
	}
	return 100.0 * float64(correct) / float64(len(ySet))
}

// toRGBResized loads image, resizes it, normalizes pixels, and flattens features.
func toRGBResized(path string, width, height int) ([]float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, err
	}

	dst := image.NewRGBA(image.Rect(0, 0, width, height))
	draw.ApproxBiLinear.Scale(dst, dst.Bounds(), img, img.Bounds(), draw.Over, nil)

	features := make([]float64, 0, width*height*3)
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			r, g, b, _ := dst.At(x, y).RGBA()
			features = append(features, float64(r>>8)/255.0)
			features = append(features, float64(g>>8)/255.0)
			features = append(features, float64(b>>8)/255.0)
		}
	}
	return features, nil
}

// listImageFiles returns supported images in deterministic sorted order.
func listImageFiles(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	files := make([]string, 0)
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		switch ext {
		case ".jpg", ".jpeg", ".png":
			files = append(files, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(files)
	return files, nil
}

// loadDayNightDataset loads labeled data from day/night folders and shuffles it.
func loadDayNightDataset(datasetRoot string, width, height int, testRatio float64, seed int64) (Dataset, error) {
	dayDir := filepath.Join(datasetRoot, "day")
	nightDir := filepath.Join(datasetRoot, "night")

	dayFiles, err := listImageFiles(dayDir)
	if err != nil {
		return Dataset{}, fmt.Errorf("read day folder: %w", err)
	}
	nightFiles, err := listImageFiles(nightDir)
	if err != nil {
		return Dataset{}, fmt.Errorf("read night folder: %w", err)
	}
	if len(dayFiles) == 0 || len(nightFiles) == 0 {
		return Dataset{}, fmt.Errorf("both day and night folders need at least one image")
	}

	allX := make([][]float64, 0, len(dayFiles)+len(nightFiles))
	allY := make([]float64, 0, len(dayFiles)+len(nightFiles))

	for _, p := range dayFiles {
		// Day images -> label 1.
		x, imgErr := toRGBResized(p, width, height)
		if imgErr != nil {
			return Dataset{}, fmt.Errorf("load image %s: %w", p, imgErr)
		}
		allX = append(allX, x)
		allY = append(allY, 1)
	}
	for _, p := range nightFiles {
		// Night images -> label 0.
		x, imgErr := toRGBResized(p, width, height)
		if imgErr != nil {
			return Dataset{}, fmt.Errorf("load image %s: %w", p, imgErr)
		}
		allX = append(allX, x)
		allY = append(allY, 0)
	}

	rng := rand.New(rand.NewSource(seed))
	indices := rng.Perm(len(allY))

	shuffledX := make([][]float64, len(allX))
	shuffledY := make([]float64, len(allY))
	for i, idx := range indices {
		shuffledX[i] = allX[idx]
		shuffledY[i] = allY[idx]
	}

	testSize := int(float64(len(shuffledY)) * testRatio)
	if testSize < 1 {
		testSize = 1
	}
	trainSize := len(shuffledY) - testSize
	if trainSize < 1 {
		return Dataset{}, fmt.Errorf("not enough samples after split; add more data or reduce test ratio")
	}

	return Dataset{
		XTrain: shuffledX[:trainSize],
		YTrain: shuffledY[:trainSize],
		XTest:  shuffledX[trainSize:],
		YTest:  shuffledY[trainSize:],
	}, nil
}

// train runs iterative training (forward -> loss -> backward -> update).
func train(
	data *Dataset,
	hiddenUnits int,
	numIterations int,
	learningRate float64,
	printEvery int,
	seed int64,
) Parameters {
	nX := len(data.XTrain[0])
	params := initializeParameters(nX, hiddenUnits, seed)

	for iter := 0; iter < numIterations; iter++ {
		// Forward pass for all training examples.
		preds := make([]float64, len(data.YTrain))
		caches := make([]Cache, len(data.YTrain))
		for i := 0; i < len(data.YTrain); i++ {
			cache := forwardOne(data.XTrain[i], &params)
			preds[i] = cache.A2
			caches[i] = cache
		}

		// Compute loss and gradients, then update parameters.
		loss := binaryCrossEntropyLoss(preds, data.YTrain)
		grads := backwardBatch(data.XTrain, data.YTrain, &params, caches)
		updateParameters(&params, &grads, learningRate)

		if printEvery > 0 && iter%printEvery == 0 {
			fmt.Printf("Binary Cross-Entropy loss after iteration %d: %.6f\n", iter, loss)
		}
	}

	return params
}

// runDayNightClassification is CLI entry for training/evaluating day-night classifier.
func runDayNightClassification() {
	dataPath := flag.String("data", "day_night_data", "Dataset root with day/ and night/")
	width := flag.Int("width", 64, "Image resize width")
	height := flag.Int("height", 64, "Image resize height")
	hidden := flag.Int("hidden", 32, "Hidden layer units")
	iters := flag.Int("iters", 2000, "Training iterations")
	lr := flag.Float64("lr", 0.01, "Learning rate")
	testRatio := flag.Float64("test-ratio", 0.2, "Test split ratio")
	seed := flag.Int64("seed", time.Now().Unix(), "Random seed")
	printEvery := flag.Int("print-every", 100, "Print cost every N iterations")
	flag.Parse()

	data, err := loadDayNightDataset(*dataPath, *width, *height, *testRatio, *seed)
	if err != nil {
		fmt.Println("Error loading dataset:", err)
		os.Exit(1)
	}

	params := train(&data, *hidden, *iters, *lr, *printEvery, *seed)
	trainAcc := Accuracy(data.XTrain, data.YTrain, &params)
	testAcc := Accuracy(data.XTest, data.YTest, &params)

	fmt.Printf("Train accuracy: %.2f%%\n", trainAcc)
	fmt.Printf("Test accuracy: %.2f%%\n", testAcc)
}
