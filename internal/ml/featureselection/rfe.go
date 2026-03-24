package featureselection

import (
	"math"
	"sort"
)

func mean(values []float64) float64 {
	sum := 0.0
	for _, v := range values {
		sum += v
	}
	return sum / float64(len(values))
}

func absPearson(a, b []float64) float64 {
	ma := mean(a)
	mb := mean(b)

	num := 0.0
	denA := 0.0
	denB := 0.0

	for i := 0; i < len(a); i++ {
		da := a[i] - ma
		db := b[i] - mb
		num += da * db
		denA += da * da
		denB += db * db
	}

	if denA == 0 || denB == 0 {
		return 0
	}

	return math.Abs(num / math.Sqrt(denA*denB))
}

func column(X [][]float64, j int) []float64 {
	out := make([]float64, len(X))
	for i := 0; i < len(X); i++ {
		out[i] = X[i][j]
	}
	return out
}

// RFERankings computes RFE-style rankings, where selected features get rank 1.
func RFERankings(X [][]float64, y []float64, nFeaturesToSelect, step int) []int {
	nFeatures := len(X[0])
	ranking := make([]int, nFeatures)
	active := make([]bool, nFeatures)

	for j := 0; j < nFeatures; j++ {
		active[j] = true
	}

	countActive := nFeatures
	nextRank := 2

	for countActive > nFeaturesToSelect {
		type scoreEntry struct {
			idx   int
			score float64
		}

		entries := make([]scoreEntry, 0, countActive)
		for j := 0; j < nFeatures; j++ {
			if !active[j] {
				continue
			}
			s := absPearson(column(X, j), y)
			entries = append(entries, scoreEntry{idx: j, score: s})
		}

		sort.Slice(entries, func(i, k int) bool {
			if entries[i].score == entries[k].score {
				return entries[i].idx < entries[k].idx
			}
			return entries[i].score < entries[k].score
		})

		toRemove := step
		remainingAfterRemove := countActive - toRemove
		if remainingAfterRemove < nFeaturesToSelect {
			toRemove = countActive - nFeaturesToSelect
		}

		for i := 0; i < toRemove; i++ {
			feat := entries[i].idx
			active[feat] = false
			ranking[feat] = nextRank
			nextRank++
			countActive--
		}
	}

	for j := 0; j < nFeatures; j++ {
		if active[j] {
			ranking[j] = 1
		}
	}

	return ranking
}
