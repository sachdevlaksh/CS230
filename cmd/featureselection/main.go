package main

import (
	"fmt"

	"ml-workbench/internal/ml/featureselection"
)

func main() {
	X := [][]float64{
		{1, 2, 3},
		{4, 5, 6},
		{7, 8, 9},
	}
	y := []float64{1, 2, 3}

	ranking := featureselection.RFERankings(X, y, 2, 1)
	fmt.Println(ranking)
}
