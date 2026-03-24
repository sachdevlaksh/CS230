package standardization

import "math"

// Standardize applies z-score scaling per column.
func Standardize(data [][]float64) [][]float64 {
	if len(data) == 0 || len(data[0]) == 0 {
		return data
	}

	rows := len(data)
	cols := len(data[0])

	means := make([]float64, cols)
	for j := 0; j < cols; j++ {
		sum := 0.0
		for i := 0; i < rows; i++ {
			sum += data[i][j]
		}
		means[j] = sum / float64(rows)
	}

	stds := make([]float64, cols)
	for j := 0; j < cols; j++ {
		varianceSum := 0.0
		for i := 0; i < rows; i++ {
			d := data[i][j] - means[j]
			varianceSum += d * d
		}
		stds[j] = math.Sqrt(varianceSum / float64(rows))
	}

	scaled := make([][]float64, rows)
	for i := 0; i < rows; i++ {
		scaled[i] = make([]float64, cols)
		for j := 0; j < cols; j++ {
			if stds[j] == 0 {
				scaled[i][j] = 0
				continue
			}
			scaled[i][j] = (data[i][j] - means[j]) / stds[j]
		}
	}

	return scaled
}
