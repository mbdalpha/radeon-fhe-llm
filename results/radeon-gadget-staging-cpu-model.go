package main

import (
	"fmt"
	"slices"

	"github.com/tuneinsight/lattigo/v6/ring"
)

type gpuProjection struct {
	degree, limbs, digits  int
	keys, moduli, inverses []uint64
}

func openGPU(_ string, degree, limbs, digits, diagonalDegree int) (*gpuProjection, error) {
	if degree != diagonalDegree {
		return nil, fmt.Errorf("CPU model needs full-degree diagonals")
	}
	return &gpuProjection{degree: degree, limbs: limbs, digits: digits}, nil
}

func (g *gpuProjection) upload(keys, moduli, inverses []uint64) error {
	if len(keys) != 2*g.degree*g.limbs*g.digits || len(moduli) != g.limbs || len(inverses) != g.limbs {
		return fmt.Errorf("invalid key upload dimensions")
	}
	g.keys, g.moduli, g.inverses = slices.Clone(keys), slices.Clone(moduli), slices.Clone(inverses)
	return nil
}

func (g *gpuProjection) group(input, output []uint64) error {
	words := g.degree * g.limbs
	if len(input) != words*g.digits || len(output) != 2*words {
		return fmt.Errorf("invalid product dimensions")
	}
	for index := range output {
		limb := (index % words) / g.degree
		q, inverse := g.moduli[limb], g.inverses[limb]
		var sum uint64
		for digit := range g.digits {
			x, y := g.keys[digit*2*words+index], input[digit*words+index%words]
			sum += ring.MRed(x, y, q, inverse)
			if sum >= q {
				sum -= q
			}
		}
		output[index] = sum
	}
	return nil
}

func (*gpuProjection) close() {}
