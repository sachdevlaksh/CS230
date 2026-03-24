package imputation

import "math"

// MeanImpute replaces NaN values column-wise using means from non-NaN values.
func MeanImpute(data [][]float64) [][]float64 {
	if len(data) == 0 || len(data[0]) == 0 {
		return data
	}

	rows := len(data)
	cols := len(data[0])

	colSums := make([]float64, cols)
	colCounts := make([]int, cols)

	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			v := data[i][j]
			if !math.IsNaN(v) {
				colSums[j] += v
				colCounts[j]++
			}
		}
	}

	colMeans := make([]float64, cols)
	for j := 0; j < cols; j++ {
		if colCounts[j] == 0 {
			colMeans[j] = 0
			continue
		}
		colMeans[j] = colSums[j] / float64(colCounts[j])
	}

	imputed := make([][]float64, rows)
	for i := 0; i < rows; i++ {
		imputed[i] = make([]float64, cols)
		for j := 0; j < cols; j++ {
			v := data[i][j]
			if math.IsNaN(v) {
				imputed[i][j] = colMeans[j]
			} else {
				imputed[i][j] = v
			}
		}
	}

	return imputed
}
