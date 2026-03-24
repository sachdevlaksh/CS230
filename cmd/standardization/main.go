package main

import (
	"fmt"

	"ml-workbench/internal/ml/standardization"
)

func main() {
	data := [][]float64{
		{0, 0},
		{0, 0},
		{1, 1},
		{1, 1},
	}

	scaledData := standardization.Standardize(data)
	for _, row := range scaledData {
		fmt.Printf("[%g %g]\n", row[0], row[1])
	}
}
