package main

import (
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"golang.org/x/image/draw"
)

type FVVerifier struct {
	// ImageSize is the square resize length used for all face images.
	ImageSize int
	// Database maps identity name -> enrolled embedding.
	Database map[string][]float64
}

// fvL2Normalize scales a vector to unit length.
func fvL2Normalize(v []float64) []float64 {
	out := make([]float64, len(v))
	norm := 0.0
	for _, x := range v {
		norm += x * x
	}
	norm = math.Sqrt(norm) + 1e-12
	for i := range v {
		out[i] = v[i] / norm
	}
	return out
}

// fvCosineSimilarity computes angular similarity between two embeddings.
func fvCosineSimilarity(a, b []float64) float64 {
	dot := 0.0
	na := 0.0
	nb := 0.0
	for i := 0; i < len(a); i++ {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	return dot / (math.Sqrt(na*nb) + 1e-12)
}

// Included for CS230 conceptual alignment.
func fvTripletLoss(anchor, positive, negative []float64, alpha float64) float64 {
	pos := 0.0
	neg := 0.0
	for i := 0; i < len(anchor); i++ {
		dp := anchor[i] - positive[i]
		dn := anchor[i] - negative[i]
		pos += dp * dp
		neg += dn * dn
	}
	loss := pos - neg + alpha
	if loss < 0 {
		return 0
	}
	return loss
}

// fvImageEmbedding converts a face image into a simple normalized embedding.
//
// Steps:
// 1) Decode and resize image.
// 2) Convert RGB to grayscale.
// 3) Standardize values.
// 4) L2-normalize final vector.
func fvImageEmbedding(path string, size int) ([]float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, err
	}

	dst := image.NewRGBA(image.Rect(0, 0, size, size))
	draw.ApproxBiLinear.Scale(dst, dst.Bounds(), img, img.Bounds(), draw.Over, nil)

	vec := make([]float64, 0, size*size)
	for y := 0; y < size; y++ {
		for x := 0; x < size; x++ {
			r, g, b, _ := dst.At(x, y).RGBA()
			gray := (0.299*float64(r>>8) + 0.587*float64(g>>8) + 0.114*float64(b>>8)) / 255.0
			vec = append(vec, gray)
		}
	}

	mean := 0.0
	for _, v := range vec {
		mean += v
	}
	mean /= float64(len(vec))

	variance := 0.0
	for _, v := range vec {
		d := v - mean
		variance += d * d
	}
	std := math.Sqrt(variance/float64(len(vec))) + 1e-6
	for i := range vec {
		vec[i] = (vec[i] - mean) / std
	}

	return fvL2Normalize(vec), nil
}

// fvListImageFiles returns supported image files in stable sorted order.
func fvListImageFiles(dir string) ([]string, error) {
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
		case ".jpg", ".jpeg", ".png", ".bmp":
			files = append(files, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(files)
	return files, nil
}

// EnrollIdentity builds one identity template by averaging multiple image embeddings.
func (v *FVVerifier) EnrollIdentity(identity string, imagePaths []string) error {
	if len(imagePaths) == 0 {
		return nil
	}
	embs := make([][]float64, 0, len(imagePaths))
	for _, p := range imagePaths {
		emb, err := fvImageEmbedding(p, v.ImageSize)
		if err != nil {
			return err
		}
		embs = append(embs, emb)
	}

	avg := make([]float64, len(embs[0]))
	for _, e := range embs {
		for i := range e {
			avg[i] += e[i]
		}
	}
	for i := range avg {
		avg[i] /= float64(len(embs))
	}
	v.Database[identity] = fvL2Normalize(avg)
	return nil
}

// EnrollDirectory enrolls all identity subfolders under root.
func (v *FVVerifier) EnrollDirectory(root string) error {
	entries, err := os.ReadDir(root)
	if err != nil {
		return err
	}
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		id := e.Name()
		paths, listErr := fvListImageFiles(filepath.Join(root, id))
		if listErr != nil {
			return listErr
		}
		if err := v.EnrollIdentity(id, paths); err != nil {
			return err
		}
	}
	return nil
}

// Verify checks a query image against one claimed identity using a threshold.
func (v *FVVerifier) Verify(imagePath, claimedID string, threshold float64) (bool, float64, error) {
	reference, ok := v.Database[claimedID]
	if !ok {
		return false, 0, fmt.Errorf("unknown identity: %s", claimedID)
	}
	query, err := fvImageEmbedding(imagePath, v.ImageSize)
	if err != nil {
		return false, 0, err
	}
	score := fvCosineSimilarity(query, reference)
	return score >= threshold, score, nil
}

// Identify returns the closest identity match and its similarity score.
func (v *FVVerifier) Identify(imagePath string) (string, float64, error) {
	if len(v.Database) == 0 {
		return "", 0, fmt.Errorf("database is empty")
	}
	query, err := fvImageEmbedding(imagePath, v.ImageSize)
	if err != nil {
		return "", 0, err
	}
	bestID := ""
	bestScore := -1.0
	for id, ref := range v.Database {
		score := fvCosineSimilarity(query, ref)
		if score > bestScore {
			bestID = id
			bestScore = score
		}
	}
	return bestID, bestScore, nil
}

// main runs enrollment and query-time identification/verification from CLI flags.
func main() {
	enrollDir := flag.String("enroll-dir", "", "Root folder with identity subfolders")
	verifyImage := flag.String("verify-image", "", "Query image path")
	claimID := flag.String("claim-id", "", "Claimed identity")
	threshold := flag.Float64("threshold", 0.75, "Verification threshold")
	size := flag.Int("size", 96, "Resize side length")
	flag.Parse()

	if *enrollDir == "" || *verifyImage == "" {
		fmt.Println("Usage: go run faceverification.go --enroll-dir <dir> --verify-image <img> [--claim-id alice]")
		os.Exit(1)
	}

	verifier := FVVerifier{ImageSize: *size, Database: map[string][]float64{}}
	if err := verifier.EnrollDirectory(*enrollDir); err != nil {
		fmt.Println("Enrollment error:", err)
		os.Exit(1)
	}

	id, score, err := verifier.Identify(*verifyImage)
	if err != nil {
		fmt.Println("Identify error:", err)
		os.Exit(1)
	}
	fmt.Printf("Best match: %s (score=%.4f)\n", id, score)

	if *claimID != "" {
		ok, s, verr := verifier.Verify(*verifyImage, *claimID, *threshold)
		if verr != nil {
			fmt.Println("Verify error:", verr)
			os.Exit(1)
		}
		verdict := "REJECT"
		if ok {
			verdict = "ACCEPT"
		}
		fmt.Printf("Claim '%s' -> %s (score=%.4f, threshold=%.2f)\n", *claimID, verdict, s, *threshold)
	}
}
