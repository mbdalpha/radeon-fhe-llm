// Replay the pinned CKKS modular reduction polynomials in plaintext.
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"os"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/mod1"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type candidate struct {
	Degree      int `json:"degree"`
	DoubleAngle int `json:"double_angle_steps"`
}

type measurement struct {
	candidate
	PolynomialDepth int     `json:"polynomial_depth"`
	BudgetedDepth   int     `json:"budgeted_depth"`
	CoefficientL1   float64 `json:"polynomial_coefficient_l1"`
	MaxSineError    float64 `json:"max_sine_approximation_error"`
	MaxResidueError float64 `json:"max_fractional_residue_error"`
	WorstInteger    int     `json:"worst_integer"`
	WorstFraction   float64 `json:"worst_fractional_input"`
	PreciseError    float64 `json:"worst_point_error_at_256_bit_precision"`
}

func chebyshev(coefficients []float64, x float64) float64 {
	var next, following float64
	for i := len(coefficients) - 1; i > 0; i-- {
		next, following = coefficients[i]+2*x*next-following, next
	}
	return coefficients[0] + x*next - following
}

func screen(params ckks.Parameters, variant candidate, halfRange int, messageRatio int) (measurement, error) {
	literal := mod1.ParametersLiteral{
		Mod1Type: mod1.CosDiscrete, DoubleAngle: variant.DoubleAngle, K: halfRange,
		Mod1Degree: variant.Degree, LogMessageRatio: messageRatio,
	}
	configuration, err := mod1.NewParametersFromLiteral(params, literal)
	if err != nil {
		return measurement{}, err
	}
	output := measurement{candidate: variant, PolynomialDepth: configuration.Mod1Poly.Depth(), BudgetedDepth: literal.Depth()}
	coefficients := make([]float64, len(configuration.Mod1Poly.Coeffs))
	for i, coefficient := range configuration.Mod1Poly.Coeffs {
		if coefficient != nil {
			coefficients[i], _ = coefficient[0].Float64()
			output.CoefficientL1 += math.Abs(coefficients[i])
		}
	}
	const halfGrid = 128
	for integer := 1 - halfRange; integer < halfRange; integer++ {
		for step := -halfGrid; step <= halfGrid; step++ {
			residue := math.Ldexp(float64(step)/halfGrid, -messageRatio)
			x := (float64(integer) + residue - 0.25) / float64(halfRange)
			value := chebyshev(coefficients, x)
			constant := configuration.Sqrt2Pi
			for range variant.DoubleAngle {
				constant *= constant
				value = 2*value*value - constant
			}
			value /= configuration.QDiff
			sine := math.Sin(2*math.Pi*residue) / (2 * math.Pi)
			output.MaxSineError = max(output.MaxSineError, math.Abs(value-sine))
			if residueError := math.Abs(value - residue); residueError > output.MaxResidueError {
				output.MaxResidueError = residueError
				output.WorstInteger, output.WorstFraction = integer, residue
			}
		}
	}
	scaled := (float64(output.WorstInteger) + output.WorstFraction - 0.25) / configuration.IntervalShrinkFactor()
	precise := configuration.Mod1Poly.Evaluate(new(big.Float).SetPrec(256).SetFloat64(scaled))[0]
	constant := new(big.Float).SetPrec(256).SetFloat64(configuration.Sqrt2Pi)
	for range variant.DoubleAngle {
		constant.Mul(constant, constant)
		precise.Mul(precise, precise)
		precise.Add(precise, precise)
		precise.Sub(precise, constant)
	}
	precise.Quo(precise, new(big.Float).SetFloat64(configuration.QDiff))
	precise.Sub(precise, new(big.Float).SetFloat64(output.WorstFraction))
	output.PreciseError, _ = precise.Abs(precise).Float64()
	return output, nil
}

func main() {
	const q0 = 8796090007553
	const halfRange = 16
	const messageRatio = 8
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: 10, Q: []uint64{q0}, LogDefaultScale: 35,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	var results []measurement
	for _, c := range []candidate{{30, 3}, {30, 2}, {31, 2}, {30, 1}, {30, 0}, {36, 2}, {62, 1}, {63, 1}, {62, 0}, {126, 0}, {127, 0}} {
		row, err := screen(params, c, halfRange, messageRatio)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		results = append(results, row)
	}
	report := struct {
		Q0           uint64        `json:"q0"`
		K            int           `json:"integer_interval_half_range"`
		MessageRatio int           `json:"log_message_ratio"`
		Candidates   []measurement `json:"candidates"`
	}{q0, halfRange, messageRatio, results}
	writer := json.NewEncoder(os.Stdout)
	writer.SetIndent("", "  ")
	if err := writer.Encode(report); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
