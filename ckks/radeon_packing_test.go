package main

import (
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func TestRadeonPairPacking(t *testing.T) {
	const candidateBaby = 64
	const warmPairs = 5
	const device = "RX 5700 XT"
	fixturePath := os.Getenv("RADEON_PACKING_FIXTURE")
	if fixturePath == "" {
		t.Skip("set RADEON_PACKING_FIXTURE for the device comparison")
	}
	fixture, err := readBlockFixture(fixturePath)
	if err != nil {
		t.Fatal(err)
	}
	params, err := defaultBlockProfile.parameters()
	if err != nil {
		t.Fatal(err)
	}
	openProjection := func(level, baby int) *gpuProjection {
		t.Helper()
		gpu, err := openGPU(device, params.N(), level+1, baby, 2*fixture.width)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(gpu.close)
		return gpu
	}
	baseline, err := prepareBlock(params, fixture.blockWeights, map[int]*gpuProjection{
		channelProjectionLevel: openProjection(channelProjectionLevel, blockBaby),
		channelOutputLevel:     openProjection(channelOutputLevel, blockBaby),
	})
	if err != nil {
		t.Fatal(err)
	}
	tuned := baseline
	tuned.pairGPU = openProjection(channelProjectionLevel, candidateBaby)
	tuned.channelTiles = slices.Clone(baseline.channelTiles)
	for i := range tuned.channelTiles {
		first, last := i*fixture.width*fixture.width, (i+1)*fixture.width*fixture.width
		tuned.channelTiles[i].pair, err = preparePairedProjection(params, fixture.wk[first:last],
			fixture.wr[first:last], fixture.width, candidateBaby, channelProjectionLevel)
		if err != nil {
			t.Fatal(err)
		}
	}
	keygen := rlwe.NewKeyGenerator(params)
	secret, public := keygen.GenKeyPairNew()
	galois := append(blockGaloisElements(params), projectionElements(params, fixture.width, candidateBaby, 1)...)
	slices.Sort(galois)
	galois = slices.Compact(galois)
	keys := rlwe.NewMemEvaluationKeySet(keygen.GenRelinearizationKeyNew(secret), keygen.GenGaloisKeysNew(galois, secret)...)
	baseline.eval = ckks.NewEvaluator(params, keys)
	tuned.eval = baseline.eval
	encoder := ckks.NewEncoder(params)
	client := rlwe.NewDecryptor(params, secret)
	sample := fixture.samples[0]
	input, err := encryptBlockInput(params, encoder, rlwe.NewEncryptor(params, public), sample.channelNorm)
	if err != nil {
		t.Fatal(err)
	}
	expected := make([]float64, fixture.width)
	for i := range expected {
		expected[i] = sample.output[i] - sample.timeResidual[i]
	}
	type measurement struct {
		Baby  int        `json:"paired_baby_steps"`
		Wall  float64    `json:"wall_seconds"`
		Level int        `json:"output_level"`
		Error valueError `json:"error"`
	}
	t.Logf("%s, ring degree %d, fixture %s", baseline.pairGPU.name, params.N(), fixture.digest)
	blocks := []*blockEvaluator{&baseline, &tuned}
	pairs := make([][2]measurement, warmPairs+1)
	for i := range pairs {
		for j := range blocks {
			block := blocks[(i+j)%len(blocks)]
			start := time.Now()
			output, err := block.channelMix(input)
			wall := time.Since(start).Seconds()
			if err != nil {
				t.Fatal(err)
			}
			gap, err := checkBlockValues(encoder, client, output, expected, 2e-3, 0.02)
			if err != nil {
				t.Fatal(err)
			}
			pairs[i][j] = measurement{block.pairGPU.babies, wall, output.Level(), gap}
			t.Logf("pair %d, paired baby steps %d, %.3f s, max error %.6g", i, block.pairGPU.babies, wall, gap.MaxAbsolute)
		}
		if pairs[i][0].Level != pairs[i][1].Level {
			t.Fatalf("pair %d returned different output levels", i)
		}
	}
	report := os.Getenv("RADEON_PACKING_REPORT")
	if report == "" {
		return
	}
	if err := writeJSONReport(report, map[string]any{
		"gpu": baseline.pairGPU.name, "ring_degree": params.N(), "fixture_sha256": fixture.digest,
		"public_fixture_positions": 1, "values_checked_per_result": len(expected), "values_checked": 2 * len(pairs) * len(expected),
		"warmup": pairs[0], "warm_pairs": pairs[1:], "output_baby_steps": blockBaby,
		"baseline_rotation_keys": len(blockGaloisElements(params)), "union_rotation_keys": len(galois),
	}); err != nil {
		t.Fatal(err)
	}
}
