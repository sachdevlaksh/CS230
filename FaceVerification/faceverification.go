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
	// Database maps identity name -> all enrolled embeddings for KNN.
	Database map[string][][]float64
}

type fvNeighbor struct {
	Label string
	Score float64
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

// EnrollIdentity stores every embedding for one identity for KNN matching.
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
	v.Database[identity] = embs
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

func (v *FVVerifier) knnNeighbors(query []float64, k int) []fvNeighbor {
	neighbors := make([]fvNeighbor, 0)
	for id, refs := range v.Database {
		for _, ref := range refs {
			neighbors = append(neighbors, fvNeighbor{Label: id, Score: fvCosineSimilarity(query, ref)})
		}
	}

	sort.Slice(neighbors, func(i, j int) bool {
		return neighbors[i].Score > neighbors[j].Score
	})

	if k < 1 {
		k = 1
	}
	if k > len(neighbors) {
		k = len(neighbors)
	}
	return neighbors[:k]
}

func (v *FVVerifier) knnVote(neighbors []fvNeighbor) (string, float64) {
	counts := map[string]int{}
	scoreSums := map[string]float64{}
	for _, n := range neighbors {
		counts[n.Label]++
		scoreSums[n.Label] += n.Score
	}

	bestID := ""
	bestCount := -1
	bestAvg := -1.0
	for id, count := range counts {
		avg := scoreSums[id] / float64(count)
		if count > bestCount || (count == bestCount && avg > bestAvg) {
			bestID = id
			bestCount = count
			bestAvg = avg
		}
	}
	return bestID, bestAvg
}

// Verify checks a query image against one claimed identity using KNN + threshold.
func (v *FVVerifier) Verify(imagePath, claimedID string, threshold float64, k int) (bool, float64, error) {
	_, ok := v.Database[claimedID]
	if !ok {
		return false, 0, fmt.Errorf("unknown identity: %s", claimedID)
	}
	query, err := fvImageEmbedding(imagePath, v.ImageSize)
	if err != nil {
		return false, 0, err
	}
	neighbors := v.knnNeighbors(query, k)
	predictedID, _ := v.knnVote(neighbors)

	claimedCount := 0
	claimedSum := 0.0
	for _, n := range neighbors {
		if n.Label == claimedID {
			claimedCount++
			claimedSum += n.Score
		}
	}
	claimedScore := 0.0
	if claimedCount > 0 {
		claimedScore = claimedSum / float64(claimedCount)
	}

	accepted := predictedID == claimedID && claimedScore >= threshold
	return accepted, claimedScore, nil
}

// Identify returns KNN-voted identity and average vote score.
func (v *FVVerifier) Identify(imagePath string, k int) (string, float64, error) {
	if len(v.Database) == 0 {
		return "", 0, fmt.Errorf("database is empty")
	}
	query, err := fvImageEmbedding(imagePath, v.ImageSize)
	if err != nil {
		return "", 0, err
	}
	neighbors := v.knnNeighbors(query, k)
	bestID, bestScore := v.knnVote(neighbors)
	return bestID, bestScore, nil
}

// main runs enrollment and query-time identification/verification from CLI flags.
func main() {
	enrollDir := flag.String("enroll-dir", "", "Root folder with identity subfolders")
	verifyImage := flag.String("verify-image", "", "Query image path")
	claimID := flag.String("claim-id", "", "Claimed identity")
	threshold := flag.Float64("threshold", 0.75, "Verification threshold")
	k := flag.Int("k", 3, "Number of neighbors for KNN")
	size := flag.Int("size", 96, "Resize side length")
	flag.Parse()

	if *enrollDir == "" || *verifyImage == "" {
		fmt.Println("Usage: go run faceverification.go --enroll-dir <dir> --verify-image <img> [--claim-id alice]")
		os.Exit(1)
	}

	verifier := FVVerifier{ImageSize: *size, Database: map[string][][]float64{}}
	if err := verifier.EnrollDirectory(*enrollDir); err != nil {
		fmt.Println("Enrollment error:", err)
		os.Exit(1)
	}

	id, score, err := verifier.Identify(*verifyImage, *k)
	if err != nil {
		fmt.Println("Identify error:", err)
		os.Exit(1)
	}
	fmt.Printf("Best match: %s (score=%.4f)\n", id, score)

	if *claimID != "" {
		ok, s, verr := verifier.Verify(*verifyImage, *claimID, *threshold, *k)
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
