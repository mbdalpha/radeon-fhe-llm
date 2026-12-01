package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/bits"
	"os"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type timeMixWeights struct {
	win, wout                         []float64
	mix, decay, c, direct, p0, p1, p2 []float64
}

type timeMixCase struct {
	timeMixWeights
	width, sequences, steps int
	input, states, branches [][]float64
	digest                  string
}

func readTimeMix(path string) (timeMixCase, error) {
	var c timeMixCase
	file, err := os.Open(path)
	if err != nil {
		return c, err
	}
	defer file.Close()
	digest := sha256.New()
	r := bufio.NewReader(io.TeeReader(file, digest))
	var h struct {
		Tag                     [4]byte
		Width, Sequences, Steps uint32
	}
	if err := binary.Read(r, binary.LittleEndian, &h); err != nil {
		return c, err
	}
	if string(h.Tag[:]) != "RCS1" || h.Width != 1024 || h.Sequences < 1 || h.Sequences > 8 || h.Steps < 1 || h.Steps > 3 {
		return c, fmt.Errorf("invalid RCS1 magic or dimensions")
	}
	c.width, c.sequences, c.steps = int(h.Width), int(h.Sequences), int(h.Steps)
	c.win, c.wout = make([]float64, c.width*c.width), make([]float64, c.width*c.width)
	for _, v := range []*[]float64{&c.mix, &c.decay, &c.c, &c.direct, &c.p0, &c.p1, &c.p2} {
		*v = make([]float64, c.width)
	}
	for _, v := range [][]float64{c.win, c.wout, c.mix, c.decay, c.c, c.direct, c.p0, c.p1, c.p2} {
		if err := binary.Read(r, binary.LittleEndian, v); err != nil {
			return c, err
		}
	}
	for _, rows := range []*[][]float64{&c.input, &c.states, &c.branches} {
		*rows = make([][]float64, c.sequences*c.steps)
		for i := range *rows {
			(*rows)[i] = make([]float64, c.width)
			if err := binary.Read(r, binary.LittleEndian, (*rows)[i]); err != nil {
				return c, err
			}
		}
	}
	if _, err := r.ReadByte(); err != io.EOF {
		return c, fmt.Errorf("unexpected trailing RCS1 data or read failure: %v", err)
	}
	c.digest = fmt.Sprintf("%x", digest.Sum(nil))
	return c, nil
}

func complement(x []float64) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = 1 - v
	}
	return out
}

type timeMixEvaluator struct {
	win, wout                                              *projection
	winGPU, woutGPU                                        *gpuProjection
	eval                                                   *ckks.Evaluator
	mix, previousMix, decay, inject, c, direct, p0, p1, p2 []float64
}

type timeMixState struct {
	previous, scan *rlwe.Ciphertext
}

func multiplyRescale(eval *ckks.Evaluator, a *rlwe.Ciphertext, other rlwe.Operand) (*rlwe.Ciphertext, error) {
	out, err := eval.MulRelinNew(a, other)
	if err != nil {
		return nil, err
	}
	return out, eval.Rescale(out, out)
}

func (tm *timeMixEvaluator) sumProducts(a *rlwe.Ciphertext, aWeight []float64, b *rlwe.Ciphertext, bWeight []float64) (*rlwe.Ciphertext, error) {
	result, err := multiplyRescale(tm.eval, a, aWeight)
	if err != nil || b == nil {
		return result, err
	}
	other, err := multiplyRescale(tm.eval, b, bWeight)
	if err != nil {
		return nil, err
	}
	return result, tm.eval.Add(result, other, result)
}

func (tm *timeMixEvaluator) step(input *rlwe.Ciphertext, state timeMixState) (*rlwe.Ciphertext, timeMixState, error) {
	mixed, err := tm.sumProducts(input, tm.mix, state.previous, tm.previousMix)
	if err != nil {
		return nil, state, fmt.Errorf("private token shift: %w", err)
	}
	x, _, err := tm.win.apply(mixed, tm.eval, tm.winGPU, false)
	if err != nil {
		return nil, state, fmt.Errorf("W_in: %w", err)
	}
	scan, err := tm.sumProducts(x, tm.inject, state.scan, tm.decay)
	if err != nil {
		return nil, state, fmt.Errorf("encrypted scan: %w", err)
	}
	z, err := tm.sumProducts(scan, tm.c, x, tm.direct)
	if err != nil {
		return nil, state, fmt.Errorf("scan output: %w", err)
	}

	// Evaluate the pretrained cubic z*(p0 + z*(p1 + p2*z)).
	gate, err := multiplyRescale(tm.eval, z, tm.p2)
	if err != nil {
		return nil, state, err
	}
	for _, weight := range [][]float64{tm.p1, tm.p0} {
		if err := tm.eval.Add(gate, weight, gate); err != nil {
			return nil, state, err
		}
		gate, err = multiplyRescale(tm.eval, z, gate)
		if err != nil {
			return nil, state, err
		}
	}
	if gate.Level() < tm.wout.level {
		return nil, state, fmt.Errorf("gate ran out of CKKS levels (%d)", gate.Level())
	}
	tm.eval.DropLevel(gate, gate.Level()-tm.wout.level)
	out, _, err := tm.wout.apply(gate, tm.eval, tm.woutGPU, false)
	if err != nil {
		return nil, state, fmt.Errorf("W_out: %w", err)
	}
	return out, timeMixState{previous: input, scan: scan}, nil
}

func exerciseTimeMix(path, device, report string) error {
	c, err := readTimeMix(path)
	if err != nil {
		return err
	}
	logQ := []int{45}
	for range 11 {
		logQ = append(logQ, 28)
	}
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: 14, LogQ: logQ, LogP: []int{40, 40}, LogDefaultScale: 28,
	})
	if err != nil {
		return err
	}
	baby := 32
	win, err := prepareProjection(params, c.win, c.width, baby, params.MaxLevel()-1)
	if err != nil {
		return err
	}
	wout, err := prepareProjection(params, c.wout, c.width, baby, 2)
	if err != nil {
		return err
	}
	winGPU, err := openGPU(device, params.N(), win.level+1, baby, 2*c.width)
	if err != nil {
		return err
	}
	defer winGPU.close()
	woutGPU, err := openGPU(device, params.N(), wout.level+1, baby, 2*c.width)
	if err != nil {
		return err
	}
	defer woutGPU.close()
	keygen := rlwe.NewKeyGenerator(params)
	secret, public := keygen.GenKeyPairNew()
	galois := win.galoisElements()
	start := time.Now()
	evalKeys := rlwe.NewMemEvaluationKeySet(keygen.GenRelinearizationKeyNew(secret), keygen.GenGaloisKeysNew(galois, secret)...)
	keySeconds := time.Since(start).Seconds()
	fmt.Printf("Prepared two learned matrices and %d rotation keys\n", len(galois))
	encoder := ckks.NewEncoder(params)
	encryptor, decryptor := rlwe.NewEncryptor(params, public), rlwe.NewDecryptor(params, secret)
	tm := timeMixEvaluator{win: win, wout: wout, winGPU: winGPU, woutGPU: woutGPU,
		eval: ckks.NewEvaluator(params, evalKeys), mix: c.mix, previousMix: complement(c.mix),
		decay: c.decay, inject: complement(c.decay), c: c.c, direct: c.direct, p0: c.p0, p1: c.p1, p2: c.p2}
	outputs, states := make([]*rlwe.Ciphertext, len(c.input)), make([]*rlwe.Ciphertext, len(c.input))
	seconds := make([]float64, len(c.input))
	carry := timeMixState{}
	for i, row := range c.input {
		if i%c.steps == 0 {
			carry = timeMixState{}
		}
		pt := ckks.NewPlaintext(params, params.MaxLevel())
		pt.LogDimensions.Cols = bits.Len(uint(c.width)) - 1
		if err := encoder.Encode(row, pt); err != nil {
			return err
		}
		input, err := encryptor.EncryptNew(pt)
		if err != nil {
			return err
		}
		start := time.Now()
		outputs[i], carry, err = tm.step(input, carry)
		seconds[i] = time.Since(start).Seconds()
		if err != nil {
			return fmt.Errorf("recurrent step %d: %w", i, err)
		}
		states[i] = carry.scan
		fmt.Printf("Evaluated encrypted recurrent step %d/%d\n", i+1, len(c.input))
	}
	verify := func(label string, observed []*rlwe.Ciphertext, expected [][]float64, tolerance float64) (float64, error) {
		var worst float64
		vals := make([]float64, c.width)
		for i, ct := range observed {
			if err := encoder.Decode(decryptor.DecryptNew(ct), vals); err != nil {
				return 0, err
			}
			for j, val := range vals {
				gap := math.Abs(val - expected[i][j])
				if math.IsNaN(gap) || gap > tolerance {
					return 0, fmt.Errorf("%s step %d channel %d: got %.9g, wanted %.9g", label, i, j, val, expected[i][j])
				}
				worst = math.Max(worst, gap)
			}
		}
		return worst, nil
	}
	stateError, err := verify("state", states, c.states, 5e-4)
	if err != nil {
		return err
	}
	branchError, err := verify("branch", outputs, c.branches, 2e-3)
	if err != nil {
		return err
	}
	fmt.Printf("Verified %d private recurrent states and branch outputs\n", len(c.input))
	payload := map[string]any{"gpu": winGPU.name, "fixture_sha256": c.digest, "channels": c.width, "sequences": c.sequences,
		"steps_per_sequence": c.steps, "state_values": len(c.input) * c.width, "branch_values": len(c.input) * c.width,
		"max_state_absolute_error": stateError, "max_branch_absolute_error": branchError, "keygen_seconds": keySeconds,
		"step_seconds": seconds, "ring_degree": params.N(), "input_level": params.MaxLevel(), "win_level": win.level, "wout_level": wout.level}
	out, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(report, append(out, '\n'), 0o644)
}
