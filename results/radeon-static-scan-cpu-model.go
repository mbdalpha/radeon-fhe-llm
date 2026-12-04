package main

import (
	"fmt"
	"math/bits"
	"os"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/utils"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

const timeOutputLevel = 2

type timeMixWeights struct {
	win, wout, mix, decay, c, direct, p0, p1, p2 []float64
}

type timeMixState struct {
	previous *rlwe.Ciphertext
	scan     scanWindow
	scaled   scaledScan
}

type gpuProjection struct{}

func openGPU(name string, _, _, _, _ int) (*gpuProjection, error) {
	if name != "CPU CKKS projection" {
		return nil, fmt.Errorf("this check requires the CPU projection evaluator")
	}
	return new(gpuProjection), nil
}
func (g *gpuProjection) close() {}

type projection struct {
	params                             ckks.Parameters
	slots, inputs, stride, baby, level int
	weightScale                        rlwe.Scale
	diagonals                          [][]uint64
	weight                             func(row, shift int) complex128
}

func prepareProjection(params ckks.Parameters, weights []float64, slots, baby, level int) (*projection, error) {
	return preparePairedProjection(params, weights, nil, slots, baby, level)
}

func preparePairedProjection(params ckks.Parameters, weights, imaginary []float64, slots, baby, level int) (*projection, error) {
	p := &projection{params: params, slots: slots, inputs: slots, stride: 1, baby: baby, level: level}
	return packProjectionDiagonals(p, func(row, shift int) complex128 {
		i := row*slots + (row+shift)&(slots-1)
		var im float64
		if imaginary != nil {
			im = imaginary[i]
		}
		return complex(weights[i], im)
	})
}

func packProjectionDiagonals(p *projection, weight func(row, shift int) complex128) (*projection, error) {
	p.weight = weight
	return p, nil
}

func (p *projection) apply(input *rlwe.Ciphertext, eval *ckks.Evaluator, _ *gpuProjection, _ bool) (*rlwe.Ciphertext, struct{}, error) {
	var stats struct{}
	if input.Level() != p.level {
		return nil, stats, fmt.Errorf("projection input level %d, want %d", input.Level(), p.level)
	}
	plain := ckks.NewPlaintext(p.params, p.level)
	plain.LogDimensions.Cols = bits.Len(uint(p.slots)) - 1
	if p.weightScale.Value.Sign() != 0 {
		plain.Scale = p.weightScale
	}
	values := make([]complex128, p.slots)
	var sum *rlwe.Ciphertext
	for shift := range p.inputs {
		rotated := input
		var err error
		if shift != 0 {
			rotated, err = eval.RotateNew(input, shift)
			if err != nil {
				return nil, stats, err
			}
		}
		for row := range values {
			values[row] = p.weight(row, shift)
		}
		if err := eval.Encoder.Encode(values, plain); err != nil {
			return nil, stats, err
		}
		term, err := eval.MulNew(rotated, plain)
		if err != nil {
			return nil, stats, err
		}
		if sum == nil {
			sum = term
		} else if err := eval.Add(sum, term, sum); err != nil {
			return nil, stats, err
		}
	}
	return sum, stats, eval.Rescale(sum, sum)
}

type normPolynomial struct{ coefficients []float64 }
type varianceBiasFit struct{ Fits bool }

func (f varianceBiasFit) matches(normPolynomial, int) bool {
	panic("not used by time projection check")
}
func normalizeRMS(*ckks.Evaluator, *rlwe.Ciphertext, []float64, normPolynomial, bool) (*rlwe.Ciphertext, error) {
	panic("not used by time projection check")
}
func normalizeWithVarianceBias(*ckks.Evaluator, *rlwe.Ciphertext, []float64, varianceBiasFit) (*rlwe.Ciphertext, error) {
	panic("not used by time projection check")
}
func normalizeRMSWithVarianceScale(*ckks.Evaluator, *rlwe.Ciphertext, []float64, normPolynomial) (*rlwe.Ciphertext, error) {
	panic("not used by time projection check")
}

func bootstrapParameters(params ckks.Parameters, logSlots int) (bootstrapping.Parameters, error) {
	literal := bootstrapping.N15QP768H192H32.BootstrappingParams
	literal.LogN = utils.Pointy(params.LogN())
	literal.LogSlots = utils.Pointy(logSlots)
	if params.LogN() == 16 {
		// More auxiliary primes reduce the number of key-switching digits.
		literal.LogP = []int{56, 56, 56, 56, 56, 56}
		if os.Getenv("RADEON_TEST_FACTORED_BOOTSTRAP") == "1" {
			literal.LogP = []int{56, 56, 56, 56, 56}
			literal.CoeffsToSlotsFactorizationDepthAndLogScales = [][]int{{44}, {44}, {44}}
			literal.SlotsToCoeffsFactorizationDepthAndLogScales = [][]int{{13, 14}, {54}}
		}
	}
	return bootstrapping.NewParametersFromLiteral(params, literal)
}

func newBootstrapper(params ckks.Parameters, logSlots int, secret *rlwe.SecretKey) (*bootstrapping.Evaluator, int, error) {
	settings, err := bootstrapParameters(params, logSlots)
	if err != nil {
		return nil, 0, err
	}
	keys, _, err := settings.GenEvaluationKeys(secret)
	if err != nil {
		return nil, 0, err
	}
	evaluator, err := bootstrapping.NewEvaluator(settings, keys)
	return evaluator, keys.BinarySize(), err
}

func refreshCiphertext(eval *ckks.Evaluator, boot *bootstrapping.Evaluator, input *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	ct, err := prepareRefreshInput(eval, input)
	if err != nil {
		return nil, err
	}
	return boot.Bootstrap(ct)
}

func prepareRefreshInput(eval *ckks.Evaluator, input *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	// With the compact modulus chain, refresh is accurate at level zero.
	// Match the scale while the last rescale prime is still available.
	ct := input.CopyNew()
	target := eval.GetParameters().DefaultScale()
	if !ct.Scale.Equal(target) {
		if ct.Level() == 0 {
			return nil, fmt.Errorf("cannot match the scale of a level-zero ciphertext")
		}
		eval.DropLevel(ct, ct.Level()-1)
		if err := eval.SetScale(ct, target); err != nil {
			return nil, fmt.Errorf("match refresh input scale: %w", err)
		}
	}
	eval.DropLevel(ct, ct.Level())
	return ct, nil
}

func multiplyRescale(eval *ckks.Evaluator, a *rlwe.Ciphertext, other rlwe.Operand) (*rlwe.Ciphertext, error) {
	out, err := eval.MulRelinNew(a, other)
	if err != nil {
		return nil, err
	}
	return out, eval.Rescale(out, out)
}
