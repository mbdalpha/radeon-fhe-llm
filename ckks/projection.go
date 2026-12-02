package main

import (
	"fmt"
	"math/bits"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// A projection stores the BSGS diagonals a giant step at a time, in NTT
// and Montgomery representation. Its output consumes one CKKS scale level.
type projection struct {
	params                             ckks.Parameters
	slots, inputs, stride, baby, level int
	diagonals                          [][]uint64
}

func prepareProjection(params ckks.Parameters, weights []float64, slots, baby, level int) (*projection, error) {
	return preparePairedProjection(params, weights, nil, slots, baby, level)
}

// An optional imaginary matrix shares all diagonal products and rotations with
// the real matrix. For real inputs the two outputs can be recovered by conjugation.
func preparePairedProjection(params ckks.Parameters, weights, imaginary []float64, slots, baby, level int) (*projection, error) {
	if slots < 2 || slots&(slots-1) != 0 || slots > params.MaxSlots() || level < 1 ||
		level > params.MaxLevel() || params.RingType() != ring.Standard {
		return nil, fmt.Errorf("invalid projection: weights=%d slots=%d baby=%d level=%d", len(weights), slots, baby, level)
	}
	inputs := len(weights) / slots
	if inputs < 2 || inputs&(inputs-1) != 0 || inputs > slots || len(weights) != slots*inputs ||
		(imaginary != nil && len(imaginary) != len(weights)) || baby < 1 || inputs%baby != 0 {
		return nil, fmt.Errorf("invalid projection matrix or stride: weights=%d slots=%d baby=%d", len(weights), slots, baby)
	}
	stride := slots / inputs
	p := &projection{params: params, slots: slots, inputs: inputs, stride: stride, baby: baby, level: level,
		diagonals: make([][]uint64, inputs/baby)}
	diagonalDegree := 2 * slots
	encoding := params
	logDegree := max(rlwe.MinLogN, bits.Len(uint(diagonalDegree))-1)
	if logDegree < params.LogN() {
		var err error
		encoding, err = ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
			LogN: logDegree, Q: params.Q()[:level+1], LogDefaultScale: params.LogDefaultScale(),
		})
		if err != nil {
			return nil, fmt.Errorf("create CKKS diagonal encoder: %w", err)
		}
	}
	encoder := ckks.NewEncoder(encoding)
	pt := ckks.NewPlaintext(encoding, level)
	pt.LogDimensions.Cols = bits.Len(uint(slots)) - 1
	pt.Scale = params.DefaultScale()
	pt.IsMontgomery = true
	poly := (level + 1) * diagonalDegree
	gap := encoding.N() / diagonalDegree
	slotsBuf := make([]complex128, slots)
	for group := range p.diagonals {
		p.diagonals[group] = make([]uint64, baby*poly)
		giant := group * baby
		for k := range baby {
			for row := range slots {
				// Each interleaved output tile uses the same repeated input.
				// The later giant rotation shifts the row within its tile.
				baseRow := p.outputIndex((row - giant*stride) & (slots - 1))
				col := (row/stride + k) & (inputs - 1)
				index := baseRow*inputs + col
				var im float64
				if imaginary != nil {
					im = imaginary[index]
				}
				slotsBuf[row] = complex(weights[index], im)
			}
			if err := encoder.Encode(slotsBuf, pt); err != nil {
				return nil, err
			}
			for limb, coeffs := range pt.Value.Coeffs {
				// Lattigo's sparse NTT repeats each coefficient in a contiguous run.
				// Sampling one coefficient per run preserves the encoded diagonal.
				for j := range diagonalDegree {
					p.diagonals[group][k*poly+limb*diagonalDegree+j] = coeffs[j*gap]
				}
			}
		}
	}
	return p, nil
}

func (p *projection) outputIndex(slot int) int {
	return slot/p.stride + (slot%p.stride)*p.inputs
}

func (p *projection) galoisElements() []uint64 {
	return projectionElements(p.params, p.inputs, p.baby, p.stride)
}

func projectionElements(params ckks.Parameters, inputs, baby, stride int) []uint64 {
	g := make([]uint64, 0, baby+inputs/baby-2)
	for i := 1; i < baby; i++ {
		g = append(g, params.GaloisElement(i*stride))
	}
	for i := baby; i < inputs; i += baby {
		g = append(g, params.GaloisElement(i*stride))
	}
	return g
}

// coefficientReference checks the whole two-polynomial RNS result without decrypting.
func coefficientReference(rotations, diagonals, moduli, inverses, output []uint64, baby, degree, diagonalDegree int) error {
	poly := len(moduli) * degree
	diagonalPoly := len(moduli) * diagonalDegree
	for i, observed := range output {
		limb := i / degree % len(moduli)
		q := moduli[limb]
		di := limb*diagonalDegree + (i%degree)/(degree/diagonalDegree)
		var expected uint64
		for k := range baby {
			expected += ring.MRed(rotations[k*2*poly+i], diagonals[k*diagonalPoly+di], q, inverses[limb])
			if expected >= q {
				expected -= q
			}
		}
		if observed != expected {
			return fmt.Errorf("RNS coefficient %d: GPU %d, CPU %d", i, observed, expected)
		}
	}
	return nil
}

type projectionStats struct {
	Coefficients    int       `json:"bit_exact_rns_coefficients"`
	GroupSeconds    []float64 `json:"gpu_group_wall_seconds_including_transfer"`
	UploadSeconds   float64   `json:"upload_rotation_seconds"`
	RotationSeconds float64   `json:"cpu_rotation_seconds"`
}

// Uploaded rotations are valid until the next upload to this GPU context.
type uploadedRotations struct {
	ciphertext                  *rlwe.Ciphertext
	gpu                         *gpuProjection
	shape                       *projection
	rotations, moduli, inverses []uint64
}

func (p *projection) upload(input *rlwe.Ciphertext, eval *ckks.Evaluator, gpu *gpuProjection) (uploadedRotations, projectionStats, error) {
	var uploaded uploadedRotations
	var stats projectionStats
	if !input.IsNTT || input.IsMontgomery || input.Degree() != 1 || input.Level() != p.level ||
		1<<input.LogDimensions.Cols != p.slots || gpu.poly != p.params.N()*(p.level+1) ||
		gpu.diagonalPoly != 2*p.slots*(p.level+1) || gpu.babies != p.baby {
		return uploaded, stats, fmt.Errorf("input ciphertext metadata differs from packed projection")
	}
	degree := p.params.N()
	moduli := p.params.Q()[:p.level+1]
	inverses := make([]uint64, len(moduli))
	for i, q := range moduli {
		inverses[i] = ring.GenMRedConstant(q)
	}
	indices := make([]int, p.baby-1)
	for i := range indices {
		indices[i] = (i + 1) * p.stride
	}
	started := time.Now()
	rotate := eval.RotateHoistedNew
	if gpu.ntt != nil {
		rotate = func(input *rlwe.Ciphertext, offsets []int) (map[int]*rlwe.Ciphertext, error) {
			return gpu.ntt.rotateHoisted(eval, input, offsets)
		}
	}
	babies, err := rotate(input, indices)
	stats.RotationSeconds = time.Since(started).Seconds()
	if err != nil {
		return uploaded, stats, err
	}
	babies[0] = input
	poly := len(moduli) * degree
	rotations := make([]uint64, 2*p.baby*poly)
	for k := range p.baby {
		for component, value := range babies[k*p.stride].Value {
			for limb, coeffs := range value.Coeffs {
				start := (2*k+component)*poly + limb*degree
				for j, word := range coeffs {
					if q := moduli[limb]; word >= q {
						word %= q
					}
					rotations[start+j] = word
				}
			}
		}
	}
	started = time.Now()
	if err := gpu.upload(rotations, moduli, inverses); err != nil {
		return uploaded, stats, err
	}
	stats.UploadSeconds = time.Since(started).Seconds()
	return uploadedRotations{ciphertext: input, gpu: gpu, shape: p, rotations: rotations, moduli: moduli, inverses: inverses}, stats, nil
}

func (p *projection) apply(input *rlwe.Ciphertext, eval *ckks.Evaluator, gpu *gpuProjection, check bool) (*rlwe.Ciphertext, projectionStats, error) {
	uploaded, stats, err := p.upload(input, eval, gpu)
	if err != nil {
		return nil, stats, err
	}
	output, err := p.applyUploaded(uploaded, eval, &stats, check)
	return output, stats, err
}

func (p *projection) applyUploaded(uploaded uploadedRotations, eval *ckks.Evaluator, stats *projectionStats, check bool) (*rlwe.Ciphertext, error) {
	var sum *rlwe.Ciphertext
	err := p.forEachGroup(uploaded, stats, check, func(i int, group *rlwe.Ciphertext) error {
		var err error
		sum, err = p.addGroup(eval, sum, group, i, stats)
		return err
	})
	if err != nil {
		return nil, err
	}
	if err := eval.Rescale(sum, sum); err != nil {
		return nil, err
	}
	return sum, nil
}

func (p *projection) forEachGroup(uploaded uploadedRotations, stats *projectionStats, check bool, visit func(int, *rlwe.Ciphertext) error) error {
	s := uploaded.shape
	if p.slots != s.slots || p.stride != s.stride || p.baby != s.baby || p.level != s.level || !p.params.Equal(&s.params) {
		return fmt.Errorf("projection shape differs from uploaded rotations")
	}
	degree := p.params.N()
	poly := len(uploaded.moduli) * degree
	buf := make([]uint64, 2*poly)
	group := ckks.NewCiphertext(p.params, 1, p.level)
	*group.MetaData = *uploaded.ciphertext.MetaData
	group.Scale = uploaded.ciphertext.Scale.Mul(p.params.DefaultScale())
	for i, diagonal := range p.diagonals {
		started := time.Now()
		if err := uploaded.gpu.group(diagonal, buf); err != nil {
			return err
		}
		stats.GroupSeconds = append(stats.GroupSeconds, time.Since(started).Seconds())
		if check {
			if err := coefficientReference(uploaded.rotations, diagonal, uploaded.moduli, uploaded.inverses, buf, p.baby, degree, 2*p.slots); err != nil {
				return fmt.Errorf("group %d: %w", i, err)
			}
			stats.Coefficients += len(buf)
		}
		for component, value := range group.Value {
			for limb, coeffs := range value.Coeffs {
				copy(coeffs, buf[component*poly+limb*degree:])
			}
		}
		if err := visit(i, group); err != nil {
			return err
		}
	}
	return nil
}

func (p *projection) addGroup(eval *ckks.Evaluator, sum, group *rlwe.Ciphertext, index int, stats *projectionStats) (*rlwe.Ciphertext, error) {
	if sum == nil {
		return group.CopyNew(), nil
	}
	started := time.Now()
	shifted, err := eval.RotateNew(group, index*p.baby*p.stride)
	stats.RotationSeconds += time.Since(started).Seconds()
	if err != nil {
		return nil, err
	}
	return sum, eval.Add(sum, shifted, sum)
}
