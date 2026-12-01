package main

/*
#cgo CFLAGS: -I${SRCDIR}/include
#cgo LDFLAGS: -lOpenCL
#include <stdlib.h>
#include "opencl.h"
*/
import "C"

import (
	_ "embed"
	"fmt"
	"unsafe"
)

//go:embed project.cl
var projectionSource string

type gpuProjection struct {
	device                            *C.ProjectionGPU
	ntt                               *gpuNTT
	name                              string
	poly, diagonalPoly, babies, limbs int
}

func openGPU(name string, degree, limbs, babies, diagonalDegree int) (*gpuProjection, error) {
	if diagonalDegree < 1 || degree%diagonalDegree != 0 {
		return nil, fmt.Errorf("diagonal encoding must divide the ring degree")
	}
	device, source := C.CString(name), C.CString(projectionSource)
	defer C.free(unsafe.Pointer(device))
	defer C.free(unsafe.Pointer(source))
	var message [4096]C.char
	gpu := C.projection_open(device, source, C.uint(degree), C.uint(limbs), C.uint(babies), C.uint(diagonalDegree), &message[0], C.size_t(len(message)))
	if gpu == nil {
		return nil, fmt.Errorf("%s", C.GoString(&message[0]))
	}
	return &gpuProjection{device: gpu, name: C.GoString(C.projection_name(gpu)), poly: degree * limbs,
		diagonalPoly: diagonalDegree * limbs, babies: babies, limbs: limbs}, nil
}

func (g *gpuProjection) close() { C.projection_close(g.device) }

func (g *gpuProjection) upload(rotations, moduli, inverses []uint64) error {
	if len(rotations) != 2*g.babies*g.poly || len(moduli) != g.limbs || len(inverses) != g.limbs {
		return fmt.Errorf("inconsistent CKKS rotation buffer dimensions")
	}
	c := C.projection_inputs(g.device, (*C.uint64_t)(&rotations[0]), (*C.uint64_t)(&moduli[0]), (*C.uint64_t)(&inverses[0]))
	if c != 0 {
		return fmt.Errorf("upload CKKS rotations and moduli: OpenCL %d", c)
	}
	return nil
}

func (g *gpuProjection) group(diagonals, output []uint64) error {
	if len(diagonals) != g.babies*g.diagonalPoly || len(output) != 2*g.poly {
		return fmt.Errorf("inconsistent CKKS projection group dimensions")
	}
	c := C.projection_group(g.device, (*C.uint64_t)(&diagonals[0]), (*C.uint64_t)(&output[0]))
	if c != 0 {
		return fmt.Errorf("evaluate CKKS diagonal group: OpenCL %d", c)
	}
	return nil
}
