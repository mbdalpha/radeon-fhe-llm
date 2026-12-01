package main

/*
#include <stdlib.h>
#include "opencl.h"
*/
import "C"

import (
	_ "embed"
	"fmt"
	"slices"
	"time"
	"unsafe"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

//go:embed ntt.cl
var nttSource string

// gpuNTT owns the device buffers and host staging space for one parameter set.
// A row is one polynomial in coefficient order with one modulus.
type gpuNTT struct {
	device          *C.NTTGPU
	name            string
	values, moduli  []uint64
	rows            [][]uint64
	limbs           []uint32
	scratch         map[int]nttScratch
	calls, rowCount int
	deviceTime      time.Duration
}

type nttScratch struct {
	coefficients ring.Poly
	digits       []ringqp.Poly
}

func openNTT(device string, params ckks.Parameters) (*gpuNTT, error) {
	n := params.N()
	if n < 256 || params.RingType() != ring.Standard || params.PCount() < 2 {
		return nil, fmt.Errorf("OpenCL NTT requires a standard ring and an RNS key-switch basis")
	}
	subrings := slices.Concat(params.RingQ().SubRings, params.RingP().SubRings)
	moduli, inverses := make([]uint64, len(subrings)), make([]uint64, len(subrings))
	roots := make([]uint64, len(subrings)*n)
	for i, r := range subrings {
		if r.Modulus >= 1<<62 || len(r.RootsForward) != n {
			return nil, fmt.Errorf("unsupported modulus or root table at index %d", i)
		}
		moduli[i], inverses[i] = r.Modulus, r.MRedConstant
		copy(roots[i*n:], r.RootsForward)
	}
	maxRows := len(subrings) * params.BaseRNSDecompositionVectorSize(params.MaxLevelQ(), params.MaxLevelP())
	selection, source := C.CString(device), C.CString(nttSource)
	defer C.free(unsafe.Pointer(selection))
	defer C.free(unsafe.Pointer(source))
	var message [4096]C.char
	ptr := C.ntt_open(selection, source, C.uint(n), C.uint(len(subrings)), C.uint(maxRows),
		(*C.uint64_t)(&moduli[0]), (*C.uint64_t)(&inverses[0]), (*C.uint64_t)(&roots[0]),
		&message[0], C.size_t(len(message)))
	if ptr == nil {
		return nil, fmt.Errorf("%s", C.GoString(&message[0]))
	}
	return &gpuNTT{device: ptr, name: C.GoString(C.ntt_name(ptr)), values: make([]uint64, maxRows*n),
		moduli: moduli, rows: make([][]uint64, 0, maxRows), limbs: make([]uint32, 0, maxRows),
		scratch: make(map[int]nttScratch)}, nil
}

func (g *gpuNTT) close() { C.ntt_close(g.device) }

func (g *gpuNTT) statistics() map[string]any {
	return map[string]any{"calls": g.calls, "polynomial_transforms": g.rowCount,
		"seconds_including_transfer": g.deviceTime.Seconds()}
}

// decompose keeps basis extension on the host and batches the forward
// transforms for all decomposition digits into one trip to the GPU. Its
// result remains valid until the next decomposition at the same level.
func (g *gpuNTT) decompose(eval *ckks.Evaluator, ct *rlwe.Ciphertext) ([]ringqp.Poly, error) {
	params := eval.GetParameters()
	levelQ, levelP := ct.Level(), params.MaxLevelP()
	q := params.RingQ().AtLevel(levelQ)
	p := params.RingP()
	scratch, ok := g.scratch[levelQ]
	if !ok {
		qp := ringqp.Ring{RingQ: q, RingP: p}
		scratch.coefficients = q.NewPoly()
		scratch.digits = make([]ringqp.Poly, params.BaseRNSDecompositionVectorSize(levelQ, levelP))
		for i := range scratch.digits {
			scratch.digits[i] = qp.NewPoly()
		}
		g.scratch[levelQ] = scratch
	}
	q.INTT(ct.Value[1], scratch.coefficients)
	g.rows, g.limbs = g.rows[:0], g.limbs[:0]
	defer func() { clear(g.rows) }()
	for digit, part := range scratch.digits {
		eval.Decomposer.DecomposeAndSplit(levelQ, levelP, p.Level()+1, digit, scratch.coefficients, part.Q, part.P)
		start, end := digit*(levelP+1), (digit+1)*(levelP+1)
		for i, row := range part.Q.Coeffs {
			if start <= i && i < end {
				copy(row, ct.Value[1].Coeffs[i])
			} else {
				g.rows = append(g.rows, row)
				g.limbs = append(g.limbs, uint32(i))
			}
		}
		for i, row := range part.P.Coeffs {
			g.rows = append(g.rows, row)
			g.limbs = append(g.limbs, uint32(params.QCount()+i))
		}
	}
	n := params.N()
	for i, row := range g.rows {
		modulus := g.moduli[g.limbs[i]]
		for j, value := range row {
			if value >= modulus {
				value %= modulus
			}
			g.values[i*n+j] = value
		}
	}
	started := time.Now()
	if rc := C.ntt_forward(g.device, (*C.uint64_t)(&g.values[0]), (*C.uint32_t)(&g.limbs[0]), C.uint(len(g.rows))); rc != 0 {
		return nil, fmt.Errorf("OpenCL forward NTT failed (%d)", rc)
	}
	g.deviceTime += time.Since(started)
	g.calls++
	g.rowCount += len(g.rows)
	for i, row := range g.rows {
		copy(row, g.values[i*n:(i+1)*n])
	}
	return scratch.digits, nil
}

func (g *gpuNTT) rotateHoisted(eval *ckks.Evaluator, ct *rlwe.Ciphertext, offsets []int) (map[int]*rlwe.Ciphertext, error) {
	digits, err := g.decompose(eval, ct)
	if err != nil {
		return nil, err
	}
	params := eval.GetParameters()
	result := make(map[int]*rlwe.Ciphertext, len(offsets)+1)
	for _, k := range offsets {
		rotated := ckks.NewCiphertext(*params, 1, ct.Level())
		if err := eval.AutomorphismHoisted(ct.Level(), ct, digits, params.GaloisElement(k), rotated); err != nil {
			return nil, err
		}
		result[k] = rotated
	}
	return result, nil
}
