package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type TWDModel struct {
	// W stores one weight per feature.
	W []float64 `json:"w"`
	// B is the scalar bias term.
	B float64 `json:"b"`
}

// twdSigmoid converts a raw score into probability in the range [0, 1].
func twdSigmoid(z float64) float64 {
	return 1.0 / (1.0 + math.Exp(-z))
}

// readWavPCM16Mono reads a WAV file and returns normalized mono samples.
//
// Supported format for this baseline:
// - RIFF/WAVE
// - 16-bit PCM
// - Mono or multi-channel (multi-channel is averaged into mono)
func readWavPCM16Mono(path string) ([]float64, int, error) {
	// Read entire file bytes.
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, err
	}
	// Basic WAV header validation.
	if len(b) < 44 || string(b[0:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return nil, 0, fmt.Errorf("unsupported wav: %s", path)
	}

	// Parse key header fields.
	numChannels := int(binary.LittleEndian.Uint16(b[22:24]))
	sampleRate := int(binary.LittleEndian.Uint32(b[24:28]))
	bitsPerSample := int(binary.LittleEndian.Uint16(b[34:36]))
	if bitsPerSample != 16 {
		return nil, 0, fmt.Errorf("only 16-bit PCM supported: %s", path)
	}

	// Walk chunks until we find the "data" chunk.
	dataOffset := 12
	dataSize := 0
	for dataOffset+8 <= len(b) {
		chunkID := string(b[dataOffset : dataOffset+4])
		chunkSize := int(binary.LittleEndian.Uint32(b[dataOffset+4 : dataOffset+8]))
		chunkStart := dataOffset + 8
		if chunkID == "data" {
			dataOffset = chunkStart
			dataSize = chunkSize
			break
		}
		dataOffset = chunkStart + chunkSize
	}
	if dataSize <= 0 || dataOffset+dataSize > len(b) {
		return nil, 0, fmt.Errorf("wav data chunk not found: %s", path)
	}

	// Convert little-endian 16-bit PCM bytes to int16 samples.
	raw := b[dataOffset : dataOffset+dataSize]
	totalSamples := len(raw) / 2
	pcm := make([]int16, totalSamples)
	for i := 0; i < totalSamples; i++ {
		pcm[i] = int16(binary.LittleEndian.Uint16(raw[i*2 : i*2+2]))
	}

	// Fast path for mono audio: just normalize to [-1, 1].
	if numChannels <= 1 {
		out := make([]float64, len(pcm))
		for i := range pcm {
			out[i] = float64(pcm[i]) / 32768.0
		}
		return out, sampleRate, nil
	}

	// For multi-channel audio, average channels to produce one mono stream.
	frames := len(pcm) / numChannels
	out := make([]float64, frames)
	for i := 0; i < frames; i++ {
		sum := 0.0
		for c := 0; c < numChannels; c++ {
			sum += float64(pcm[i*numChannels+c]) / 32768.0
		}
		out[i] = sum / float64(numChannels)
	}
	return out, sampleRate, nil
}

// frameEnergyFeatures extracts coarse time-localized energy features.
//
// This is a simple baseline feature extractor:
// 1) Split signal into numFrames chunks.
// 2) Compute average energy per chunk.
// 3) Standardize features (zero mean, unit variance).
func frameEnergyFeatures(signal []float64, numFrames int) []float64 {
	if len(signal) == 0 {
		return make([]float64, numFrames)
	}
	frameLen := len(signal) / numFrames
	if frameLen < 1 {
		frameLen = 1
	}

	feats := make([]float64, numFrames)
	for i := 0; i < numFrames; i++ {
		start := i * frameLen
		end := start + frameLen
		if i == numFrames-1 || end > len(signal) {
			end = len(signal)
		}
		if start >= len(signal) {
			// If we ran out of samples, pad remaining features with 0.
			feats[i] = 0
			continue
		}
		energy := 0.0
		count := float64(end - start)
		for j := start; j < end; j++ {
			energy += signal[j] * signal[j]
		}
		// Mean squared amplitude in this frame.
		feats[i] = energy / math.Max(count, 1)
	}

	// Standardize to keep feature scale stable for gradient descent.
	mean := 0.0
	for _, v := range feats {
		mean += v
	}
	mean /= float64(len(feats))

	variance := 0.0
	for _, v := range feats {
		d := v - mean
		variance += d * d
	}
	std := math.Sqrt(variance/float64(len(feats))) + 1e-6
	for i := range feats {
		feats[i] = (feats[i] - mean) / std
	}
	return feats
}

// dot computes vector dot product.
func dot(a, b []float64) float64 {
	s := 0.0
	for i := 0; i < len(a); i++ {
		s += a[i] * b[i]
	}
	return s
}

// trainLogistic trains a binary logistic regression model using BCE loss.
//
// features shape: [numExamples][numFeatures]
// labels shape:   [numExamples] with values 0 or 1
func trainLogistic(features [][]float64, labels []float64, lr float64, iters int, printEvery int) TWDModel {
	n := len(features[0])
	w := make([]float64, n)
	b := 0.0
	m := float64(len(labels))

	for iter := 0; iter < iters; iter++ {
		// Gradients for this iteration.
		dw := make([]float64, n)
		db := 0.0
		loss := 0.0

		for i := 0; i < len(labels); i++ {
			// Forward step for one example.
			z := dot(w, features[i]) + b
			a := twdSigmoid(z)
			y := labels[i]

			// Binary cross-entropy accumulation.
			loss += y*math.Log(a+1e-12) + (1-y)*math.Log(1-a+1e-12)
			// Backward step: derivative of BCE+sigmoid simplifies to (a - y).
			dz := a - y
			for j := 0; j < n; j++ {
				dw[j] += dz * features[i][j]
			}
			db += dz
		}

		// Average gradients and update parameters.
		for j := 0; j < n; j++ {
			dw[j] /= m
			w[j] -= lr * dw[j]
		}
		db /= m
		b -= lr * db

		if printEvery > 0 && iter%printEvery == 0 {
			fmt.Printf("Binary Cross-Entropy loss after iter %d: %.6f\n", iter, -loss/m)
		}
	}

	return TWDModel{W: w, B: b}
}

// predictProbability returns trigger probability for one feature vector.
func predictProbability(model TWDModel, x []float64) float64 {
	return twdSigmoid(dot(model.W, x) + model.B)
}

// listWavs returns all wav files in a directory (sorted for determinism).
func listWavs(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	files := make([]string, 0)
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		if strings.ToLower(filepath.Ext(e.Name())) == ".wav" {
			files = append(files, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(files)
	return files, nil
}

// loadDataset loads positive/negative wav clips, extracts features, and shuffles.
func loadDataset(root string, numFrames int, seed int64) ([][]float64, []float64, error) {
	// Positive clips contain trigger word.
	posFiles, err := listWavs(filepath.Join(root, "positive"))
	if err != nil {
		return nil, nil, err
	}
	// Negative clips do not contain trigger word.
	negFiles, err := listWavs(filepath.Join(root, "negative"))
	if err != nil {
		return nil, nil, err
	}
	if len(posFiles) == 0 || len(negFiles) == 0 {
		return nil, nil, fmt.Errorf("both positive and negative folders need wav files")
	}

	x := make([][]float64, 0, len(posFiles)+len(negFiles))
	y := make([]float64, 0, len(posFiles)+len(negFiles))

	// Label positive class as 1.
	for _, p := range posFiles {
		sig, _, rerr := readWavPCM16Mono(p)
		if rerr != nil {
			return nil, nil, rerr
		}
		x = append(x, frameEnergyFeatures(sig, numFrames))
		y = append(y, 1)
	}
	// Label negative class as 0.
	for _, p := range negFiles {
		sig, _, rerr := readWavPCM16Mono(p)
		if rerr != nil {
			return nil, nil, rerr
		}
		x = append(x, frameEnergyFeatures(sig, numFrames))
		y = append(y, 0)
	}

	// Shuffle to avoid order bias during training.
	rng := rand.New(rand.NewSource(seed))
	perm := rng.Perm(len(y))
	shuffledX := make([][]float64, len(x))
	shuffledY := make([]float64, len(y))
	for i, idx := range perm {
		shuffledX[i] = x[idx]
		shuffledY[i] = y[idx]
	}
	return shuffledX, shuffledY, nil
}

// saveModel writes model weights/bias to JSON file.
func saveModel(path string, model TWDModel) error {
	b, err := json.MarshalIndent(model, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0644)
}

// loadModel restores model weights/bias from JSON file.
func loadModel(path string) (TWDModel, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return TWDModel{}, err
	}
	var m TWDModel
	if err := json.Unmarshal(b, &m); err != nil {
		return TWDModel{}, err
	}
	return m, nil
}

// main supports two modes:
// 1) train mode: load dataset -> train -> save model
// 2) load-only mode: load existing model from disk
//
// In either mode, if --query is provided, it runs trigger prediction on that clip.
func main() {
	// CLI flags for training and inference.
	dataDir := flag.String("data", "", "Dataset root containing positive/ and negative/")
	query := flag.String("query", "", "Optional query wav for detection")
	frames := flag.Int("frames", 40, "Number of frame-energy features")
	iters := flag.Int("iters", 3000, "Training iterations")
	lr := flag.Float64("lr", 0.05, "Learning rate")
	threshold := flag.Float64("threshold", 0.5, "Decision threshold")
	seed := flag.Int64("seed", 42, "Random seed")
	printEvery := flag.Int("print-every", 200, "Print loss every N iterations")
	modelPath := flag.String("model", "trigger_model.json", "Model path for save/load")
	loadOnly := flag.Bool("load-only", false, "Skip training and load model from --model")
	flag.Parse()

	var model TWDModel
	var err error

	if *loadOnly {
		// In load-only mode, we skip training and reuse a saved model.
		model, err = loadModel(*modelPath)
		if err != nil {
			fmt.Println("Load model error:", err)
			os.Exit(1)
		}
	} else {
		// In training mode, --data is required.
		if *dataDir == "" {
			fmt.Println("--data is required unless --load-only is true")
			os.Exit(1)
		}
		// Build features/labels from wav folders.
		x, y, derr := loadDataset(*dataDir, *frames, *seed)
		if derr != nil {
			fmt.Println("Dataset error:", derr)
			os.Exit(1)
		}

		// Train logistic regression baseline.
		model = trainLogistic(x, y, *lr, *iters, *printEvery)
		// Persist model so inference can be run later without retraining.
		if serr := saveModel(*modelPath, model); serr != nil {
			fmt.Println("Save model warning:", serr)
		}

		// Quick training accuracy report.
		correct := 0
		for i := 0; i < len(y); i++ {
			p := predictProbability(model, x[i])
			pred := 0.0
			if p >= 0.5 {
				pred = 1.0
			}
			if pred == y[i] {
				correct++
			}
		}
		acc := 100.0 * float64(correct) / float64(len(y))
		fmt.Printf("Training accuracy: %.2f%%\n", acc)
	}

	if *query != "" {
		// Inference on a single query wav clip.
		sig, _, qerr := readWavPCM16Mono(*query)
		if qerr != nil {
			fmt.Println("Query error:", qerr)
			os.Exit(1)
		}
		xq := frameEnergyFeatures(sig, *frames)
		prob := predictProbability(model, xq)
		verdict := "NO TRIGGER"
		if prob >= *threshold {
			verdict = "TRIGGER DETECTED"
		}
		fmt.Printf("Query probability=%.4f -> %s (threshold=%.2f)\n", prob, verdict, *threshold)
	}
}
