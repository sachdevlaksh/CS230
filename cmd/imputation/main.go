package main

import (
	"fmt"
	"math"

	"ml-workbench/internal/ml/imputation"
)

func main() {
	data := [][]float64{
		{7, 2, math.NaN()},
		{4, math.NaN(), math.NaN()},
		{10, 5, 1},
	}

	imputedData := imputation.MeanImpute(data)
	for _, row := range imputedData {
		fmt.Printf("[%g %g %g]\n", row[0], row[1], row[2])
	}
}
