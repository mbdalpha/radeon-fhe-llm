package main

import (
	"context"
	"fmt"
	"math"
	"math/bits"
	"runtime/pprof"
	"slices"
	"strconv"
	"time"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

const (
	timeProjectionLevel    = 10
	timeOutputLevel        = 2
	channelProjectionLevel = 6
	channelOutputLevel     = 2
)

type channelPacking int

const (
	standardChannelPacking channelPacking = blockBaby
	wideChannelPacking     channelPacking = 64
)

type channelTile struct {
	pair, output *projection
	q, r         [][]float64
}

type blockEvaluator struct {
	eval         *ckks.Evaluator
	boot         *bootstrapping.Evaluator
	timeMix      timeMixEvaluator
	timeGain     []float64
	channelGain  []float64
	norms        [2]normPolynomial
	channelTiles []channelTile
	pairGPU      *gpuProjection
	outputGPU    *gpuProjection
	refreshCount int
	refreshTime  time.Duration
}

func (b *blockEvaluator) refreshTo(ct *rlwe.Ciphertext, required int) (*rlwe.Ciphertext, error) {
	if ct.Level() >= required {
		return ct, nil
	}
	start := time.Now()
	out, err := refreshCiphertext(b.eval, b.boot, ct)
	if err != nil {
		return nil, err
	}
	if out.Level() < required {
		return nil, fmt.Errorf("refresh gave level %d, want at least %d", out.Level(), required)
	}
	b.refreshCount++
	b.refreshTime += time.Since(start)
	return out, nil
}

func (b *blockEvaluator) linear(x *rlwe.Ciphertext, coefficient, offset []float64) (*rlwe.Ciphertext, error) {
	result, err := multiplyRescale(b.eval, x, coefficient)
	if err != nil {
		return nil, err
	}
	return result, b.eval.Add(result, offset, result)
}

func (b *blockEvaluator) channelMix(x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	input := x.CopyNew()
	b.eval.DropLevel(input, input.Level()-channelProjectionLevel)
	uploaded, _, err := b.channelTiles[0].pair.upload(input, b.eval, b.pairGPU)
	if err != nil {
		return nil, err
	}
	outputProjection := b.channelTiles[0].output
	groups := make([]*rlwe.Ciphertext, len(outputProjection.diagonals))
	for i, tile := range b.channelTiles {
		var stats projectionStats
		kr, err := tile.pair.applyUploaded(uploaded, b.eval, &stats, false)
		if err != nil {
			return nil, fmt.Errorf("W_k and W_r tile %d: %w", i, err)
		}
		conjugate, err := b.eval.ConjugateNew(kr)
		if err != nil {
			return nil, err
		}
		k, err := b.eval.AddNew(kr, conjugate)
		if err != nil {
			return nil, err
		}
		r, err := b.eval.SubNew(kr, conjugate)
		if err != nil {
			return nil, err
		}
		if err := b.eval.Mul(r, complex(0, -1), r); err != nil {
			return nil, err
		}
		// k and r are doubled. The factors of two are folded into q and r.
		// Split the cubic into a linear term and a linear term times k².
		square, err := multiplyRescale(b.eval, k, k)
		if err != nil {
			return nil, err
		}
		low, err := b.linear(k, tile.q[1], tile.q[0])
		if err != nil {
			return nil, err
		}
		high, err := b.linear(k, tile.q[3], tile.q[2])
		if err != nil {
			return nil, err
		}
		act, err := multiplyRescale(b.eval, square, high)
		if err != nil {
			return nil, err
		}
		if err := b.eval.Add(act, low, act); err != nil {
			return nil, err
		}
		gateFactor, err := b.linear(r, tile.r[2], tile.r[1])
		if err != nil {
			return nil, err
		}
		gate, err := multiplyRescale(b.eval, r, gateFactor)
		if err != nil {
			return nil, err
		}
		if err := b.eval.Add(gate, tile.r[0], gate); err != nil {
			return nil, err
		}
		product, err := multiplyRescale(b.eval, act, gate)
		if err != nil {
			return nil, err
		}
		rotations, stats, err := tile.output.upload(product, b.eval, b.outputGPU)
		if err != nil {
			return nil, fmt.Errorf("W_v tile %d: %w", i, err)
		}
		err = tile.output.forEachGroup(rotations, &stats, false, func(j int, part *rlwe.Ciphertext) error {
			if groups[j] == nil {
				groups[j] = part.CopyNew()
				return nil
			}
			if !groups[j].Scale.Equal(part.Scale) {
				return fmt.Errorf("W_v group %d scale differs between tiles", j)
			}
			return b.eval.Add(groups[j], part, groups[j])
		})
		if err != nil {
			return nil, fmt.Errorf("W_v tile %d: %w", i, err)
		}
	}
	// Each giant rotation has the same offset for all four tiles.
	// Rotate their sum once, then rescale the completed output.
	sum := groups[0]
	var stats projectionStats
	for i := 1; i < len(groups); i++ {
		var err error
		sum, err = outputProjection.addGroup(b.eval, sum, groups[i], i, &stats)
		if err != nil {
			return nil, err
		}
	}
	if err := b.eval.Rescale(sum, sum); err != nil {
		return nil, err
	}
	return sum, nil
}

type blockResult struct {
	timeNorm, timeResidual, channelNorm, output *rlwe.Ciphertext
	state                                       timeMixState
}

func (b *blockEvaluator) normalize(ct *rlwe.Ciphertext, site int, gain []float64) (*rlwe.Ciphertext, error) {
	// Reserve one level for the bootstrapper to adjust a noncanonical scale.
	input, err := b.refreshTo(ct, 4+bits.Len(uint(len(b.norms[site].coefficients)-1)))
	if err != nil {
		return nil, err
	}
	return rmsNormalize(b.eval, input, gain, b.norms[site])
}

func (b *blockEvaluator) step(ct *rlwe.Ciphertext, state timeMixState) (blockResult, error) {
	var out blockResult
	var err error
	if out.timeNorm, err = b.normalize(ct, 0, b.timeGain); err != nil {
		return out, fmt.Errorf("time-mix normalization: %w", err)
	}
	out.timeNorm, err = b.refreshTo(out.timeNorm, timeProjectionLevel+1)
	if err != nil {
		return out, fmt.Errorf("time-mix input refresh: %w", err)
	}
	if state.scan != nil {
		// The scan and readout each drop a level, followed by the cubic gate.
		state.scan, err = b.refreshTo(state.scan, timeOutputLevel+5)
		if err != nil {
			return out, fmt.Errorf("scan state refresh: %w", err)
		}
	}
	timeBranch, carried, err := b.timeMix.step(out.timeNorm, state)
	if err != nil {
		return out, err
	}
	out.state = carried
	out.timeResidual, err = b.eval.AddNew(ct, timeBranch)
	if err != nil {
		return out, err
	}
	out.channelNorm, err = b.normalize(out.timeResidual, 1, b.channelGain)
	if err != nil {
		return out, fmt.Errorf("channel-mix normalization: %w", err)
	}
	out.channelNorm, err = b.refreshTo(out.channelNorm, channelProjectionLevel)
	if err != nil {
		return out, fmt.Errorf("channel-mix input refresh: %w", err)
	}
	channelBranch, err := b.channelMix(out.channelNorm)
	if err != nil {
		return out, err
	}
	out.output, err = b.eval.AddNew(out.timeResidual, channelBranch)
	return out, err
}

func prepareBlock(params ckks.Parameters, f blockWeights, gpus map[int]*gpuProjection) (blockEvaluator, error) {
	var b blockEvaluator
	win, err := prepareProjection(params, f.time.win, f.width, blockBaby, timeProjectionLevel)
	if err != nil {
		return b, err
	}
	wout, err := prepareProjection(params, f.time.wout, f.width, blockBaby, timeOutputLevel)
	if err != nil {
		return b, err
	}
	tiles := make([]channelTile, f.hidden/f.width)
	for i := range tiles {
		first, last := i*f.width, (i+1)*f.width
		kr, err := preparePairedProjection(params, f.wk[first*f.width:last*f.width], f.wr[first*f.width:last*f.width],
			f.width, gpus[channelProjectionLevel].babies, channelProjectionLevel)
		if err != nil {
			return b, err
		}
		weights := make([]float64, f.width*f.width)
		for row := range f.width {
			copy(weights[row*f.width:], f.wv[row*f.hidden+first:row*f.hidden+last])
		}
		wv, err := prepareProjection(params, weights, f.width, blockBaby, channelOutputLevel)
		if err != nil {
			return b, err
		}
		scaleCoefficients := func(coefficients [][]float64) [][]float64 {
			out := make([][]float64, len(coefficients))
			for power, values := range coefficients {
				out[power] = make([]float64, f.width)
				for j, value := range values[first:last] {
					out[power][j] = math.Ldexp(value, -power)
				}
			}
			return out
		}
		tiles[i] = channelTile{pair: kr, output: wv, q: scaleCoefficients(f.q), r: scaleCoefficients(f.r)}
	}
	weights := f.time
	tm := timeMixEvaluator{win: win, wout: wout, winGPU: gpus[timeProjectionLevel], woutGPU: gpus[timeOutputLevel],
		mix: weights.mix, previousMix: complement(weights.mix),
		decay: weights.decay, inject: complement(weights.decay), c: weights.c, direct: weights.direct,
		p0: weights.p0, p1: weights.p1, p2: weights.p2}
	b = blockEvaluator{timeMix: tm, timeGain: f.timeGain, channelGain: f.channelGain,
		norms: f.norms, channelTiles: tiles, pairGPU: gpus[channelProjectionLevel], outputGPU: gpus[channelOutputLevel]}
	fmt.Printf("Prepared %d paired channel-mix tiles and two time-mix projections\n", len(tiles))
	return b, nil
}

func openBlockProjections(params ckks.Parameters, device string, ntt *gpuNTT, packing channelPacking) (map[int]*gpuProjection, func(), error) {
	gpus := make(map[int]*gpuProjection)
	closeAll := func() {
		for _, gpu := range gpus {
			gpu.close()
		}
	}
	for _, level := range []int{timeProjectionLevel, timeOutputLevel, channelProjectionLevel} {
		baby := blockBaby
		if level == channelProjectionLevel {
			baby = int(packing)
		}
		gpu, err := openGPU(device, params.N(), level+1, baby, 2*blockWidth)
		if err != nil {
			closeAll()
			return nil, nil, err
		}
		gpu.ntt = ntt
		gpus[level] = gpu
	}
	return gpus, closeAll, nil
}

func blockGaloisElements(params ckks.Parameters) []uint64 {
	galois := append(projectionElements(params, blockWidth, blockBaby, 1),
		params.GaloisElementsForInnerSum(1, blockWidth)...)
	galois = append(galois, params.GaloisElementForComplexConjugation())
	slices.Sort(galois)
	return slices.Compact(galois)
}

func exerciseBlocks(fixtures []blockFixture, profile blockProfile, device, report string, count int, channelOnly, gpuTransforms bool) error {
	f := fixtures[0]
	if channelOnly && len(fixtures) != 1 {
		return fmt.Errorf("channel-only verification takes one block fixture")
	}
	if count < 0 || count > len(f.samples) {
		return fmt.Errorf("sample count must be between 0 and %d", len(f.samples))
	}
	if count == 0 {
		count = len(f.samples)
	}
	for i := 1; i < len(fixtures); i++ {
		current, previous := fixtures[i], fixtures[i-1]
		if current.width != f.width || current.hidden != f.hidden || current.sequences != f.sequences || current.steps != f.steps {
			return fmt.Errorf("block %d fixture shape differs from the first block", i)
		}
		for j := range current.samples {
			if !slices.Equal(current.samples[j].input, previous.samples[j].output) {
				return fmt.Errorf("block %d input %d differs from the preceding plaintext output", i, j)
			}
		}
	}
	params, err := profile.parameters()
	if err != nil {
		return err
	}
	start := time.Now()
	var ntt *gpuNTT
	if gpuTransforms {
		ntt, err = openNTT(device, params)
		if err != nil {
			return err
		}
		defer ntt.close()
	}
	gpus, closeGPUs, err := openBlockProjections(params, device, ntt, standardChannelPacking)
	if err != nil {
		return err
	}
	defer closeGPUs()
	b, err := prepareBlock(params, f.blockWeights, gpus)
	if err != nil {
		return err
	}
	encodingSeconds := time.Since(start).Seconds()

	start = time.Now()
	keygen := rlwe.NewKeyGenerator(params)
	secret, public := keygen.GenKeyPairNew()
	galois := blockGaloisElements(params)
	keys := rlwe.NewMemEvaluationKeySet(keygen.GenRelinearizationKeyNew(secret), keygen.GenGaloisKeysNew(galois, secret)...)
	eval := ckks.NewEvaluator(params, keys)
	b.eval, b.timeMix.eval = eval, eval
	encoder := ckks.NewEncoder(params)
	encryptor := rlwe.NewEncryptor(params, public)
	client := rlwe.NewDecryptor(params, secret)
	if channelOnly {
		var worst valueError
		channelSeconds := make([]float64, count)
		for i, sample := range f.samples[:count] {
			in, err := encryptBlockInput(params, encoder, encryptor, sample.channelNorm)
			if err != nil {
				return err
			}
			start := time.Now()
			out, err := b.channelMix(in)
			channelSeconds[i] = time.Since(start).Seconds()
			if err != nil {
				return fmt.Errorf("channel-mix sample %d: %w", i, err)
			}
			expected := make([]float64, f.width)
			for j := range expected {
				expected[j] = sample.output[j] - sample.timeResidual[j]
			}
			gap, err := checkBlockValues(encoder, client, out, expected, 2e-3, 0.02)
			if err != nil {
				return fmt.Errorf("channel-mix sample %d: %w", i, err)
			}
			worst.MaxAbsolute = math.Max(worst.MaxAbsolute, gap.MaxAbsolute)
			worst.RelativeRMS = math.Max(worst.RelativeRMS, gap.RelativeRMS)
			fmt.Printf("Verified encrypted channel-mix sample %d/%d\n", i+1, count)
		}
		payload := map[string]any{"fixture_sha256": f.digest, "gpu": b.pairGPU.name,
			"samples": count, "values_checked": count * f.width, "error": worst, "channel_hidden_width": f.hidden,
			"paired_projection_tiles": len(b.channelTiles), "channel_pair_rotation_uploads_per_step": 1,
			"channel_wall_seconds": channelSeconds}
		if ntt != nil {
			payload["device_ntt"] = ntt.statistics()
		}
		return writeJSONReport(report, payload)
	}
	boot, keyBytes, err := newBootstrapper(params, bits.Len(uint(f.width))-1, secret)
	if err != nil {
		return err
	}
	keySeconds := time.Since(start).Seconds()
	fmt.Printf("Prepared %d residual rotation keys and refresh keys\n", len(galois))
	ciphertexts := make([]*rlwe.Ciphertext, count)
	for i, sample := range f.samples[:count] {
		ciphertexts[i], err = encryptBlockInput(params, encoder, encryptor, sample.input)
		if err != nil {
			return err
		}
	}
	layers := make([]blockRun, len(fixtures))
	for i, fixture := range fixtures {
		if i > 0 {
			start = time.Now()
			b, err = prepareBlock(params, fixture.blockWeights, gpus)
			if err != nil {
				return fmt.Errorf("prepare block %d: %w", i, err)
			}
			encodingSeconds += time.Since(start).Seconds()
			b.eval, b.timeMix.eval = eval, eval
		}
		b.boot = boot
		pprof.Do(context.Background(), pprof.Labels("phase", "block", "layer", strconv.Itoa(i)), func(context.Context) {
			layers[i], err = b.run(ciphertexts, f.steps, i)
		})
		if err != nil {
			return err
		}
		for j, result := range layers[i].results {
			ciphertexts[j] = result.output
		}
	}
	payload := map[string]any{"gpu": b.outputGPU.name, "steps": count, "values_checked_per_site": count * f.width,
		"weight_encoding_seconds": encodingSeconds, "setup_keys_seconds": keySeconds,
		"bootstrap_key_bytes": keyBytes, "residual_key_bytes": keys.BinarySize(),
		"projection_applications_per_step": 2 + len(b.channelTiles)*2, "channel_hidden_width": f.hidden,
		"channel_pair_rotation_uploads_per_step": 1,
		"residual_degree":                        params.N(), "bootstrap_degree": boot.BootstrappingParameters.N(),
		"residual_log_default_scale": params.LogDefaultScale(), "bootstrap_log_qp": boot.BootstrappingParameters.LogQP()}
	if ntt != nil {
		payload["device_ntt"] = ntt.statistics()
	}
	layerReports := make([]map[string]any, len(layers))
	for i, layer := range layers {
		r, err := layer.verify(fixtures[i], encoder, client)
		if err != nil {
			return fmt.Errorf("block %d: %w", i, err)
		}
		layerReports[i] = r
	}
	if len(layerReports) == 1 {
		for key, value := range layerReports[0] {
			payload[key] = value
		}
	} else {
		payload["layers"] = layerReports
	}
	return writeJSONReport(report, payload)
}

type blockRun struct {
	results        []blockResult
	seconds        []float64
	refreshes      []int
	refreshSeconds []float64
}

func (b *blockEvaluator) run(inputs []*rlwe.Ciphertext, steps, layer int) (blockRun, error) {
	count := len(inputs)
	run := blockRun{
		results: make([]blockResult, count), seconds: make([]float64, count),
		refreshes: make([]int, count), refreshSeconds: make([]float64, count),
	}
	var state timeMixState
	for i, input := range inputs {
		if i%steps == 0 {
			state = timeMixState{}
		}
		start := time.Now()
		previousRefreshes, previousRefreshTime := b.refreshCount, b.refreshTime
		result, err := b.step(input, state)
		if err != nil {
			return run, fmt.Errorf("block %d sample %d: %w", layer, i, err)
		}
		run.results[i], run.seconds[i] = result, time.Since(start).Seconds()
		run.refreshes[i] = b.refreshCount - previousRefreshes
		run.refreshSeconds[i] = (b.refreshTime - previousRefreshTime).Seconds()
		state = result.state
		fmt.Printf("Evaluated encrypted block %d for sample %d/%d (%d refreshes)\n", layer, i+1, count, run.refreshes[i])
	}
	return run, nil
}

func (r blockRun) verify(f blockFixture, encoder *ckks.Encoder, client *rlwe.Decryptor) (map[string]any, error) {
	maxErrors := make(map[string]valueError)
	for i, result := range r.results {
		s := f.samples[i]
		for _, check := range []struct {
			name      string
			output    *rlwe.Ciphertext
			expected  []float64
			tolerance float64
		}{
			{"time_norm", result.timeNorm, s.timeNorm, 3e-3},
			{"scan", result.state.scan, s.scan, 5e-4},
			{"time_residual", result.timeResidual, s.timeResidual, 1e-3},
			{"channel_norm", result.channelNorm, s.channelNorm, 5e-3},
			{"output", result.output, s.output, 2e-3},
		} {
			gap, err := checkBlockValues(encoder, client, check.output, check.expected, check.tolerance, 0.02)
			if err != nil {
				return nil, fmt.Errorf("sample %d %s: %w", i, check.name, err)
			}
			previous := maxErrors[check.name]
			maxErrors[check.name] = valueError{MaxAbsolute: math.Max(gap.MaxAbsolute, previous.MaxAbsolute),
				RelativeRMS: math.Max(gap.RelativeRMS, previous.RelativeRMS)}
		}
	}
	return map[string]any{"fixture_sha256": f.digest, "errors": maxErrors, "step_seconds": r.seconds,
		"refresh_count_per_step": r.refreshes, "refresh_seconds_per_step": r.refreshSeconds,
		"ckks_output_level": r.results[0].output.Level()}, nil
}
