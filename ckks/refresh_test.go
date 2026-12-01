package main

import (
	"math/bits"
	"os"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func TestRefreshControl(t *testing.T) {
	testRefreshControl(t, 15)
}

func TestLargerRingRefreshControl(t *testing.T) {
	testRefreshControl(t, 16)
}

func testRefreshControl(t *testing.T, logN int) {
	t.Helper()
	fixture := os.Getenv("RADEON_BLOCK_FIXTURE")
	if fixture == "" {
		t.Skip("set RADEON_BLOCK_FIXTURE to replay a checkpoint activation")
	}
	f, err := readBlockFixture(fixture)
	if err != nil {
		t.Fatal(err)
	}
	control := f.samples[0].timeNorm
	logSlots := bits.Len(uint(len(control))) - 1
	params, err := blockParametersAtLogN(logN)
	if err != nil {
		t.Fatal(err)
	}
	secret, public := rlwe.NewKeyGenerator(params).GenKeyPairNew()
	boot, _, err := newBootstrapper(params, logSlots, secret)
	if err != nil {
		t.Fatal(err)
	}
	encoder := ckks.NewEncoder(params)
	client := rlwe.NewDecryptor(params, secret)
	encryptor := rlwe.NewEncryptor(params, public)
	eval := ckks.NewEvaluator(params, nil)
	for _, tc := range []struct {
		name  string
		level int
		scale float64
	}{
		{"base_level", 0, 1},
		{"one_level", 1, 1},
		{"noncanonical_scale", 1, 1.017},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pt := ckks.NewPlaintext(params, tc.level)
			pt.LogDimensions.Cols = logSlots
			pt.Scale = pt.Scale.Mul(rlwe.NewScale(tc.scale))
			if err := encoder.Encode(control, pt); err != nil {
				t.Fatal(err)
			}
			ct, err := encryptor.EncryptNew(pt)
			if err != nil {
				t.Fatal(err)
			}
			refreshed, err := refreshCiphertext(eval, boot, ct)
			if err != nil {
				t.Fatal(err)
			}
			if refreshed.Level() != params.MaxLevel() {
				t.Fatalf("refresh returned level %d, want %d", refreshed.Level(), params.MaxLevel())
			}
			gap, err := checkBlockValues(encoder, client, refreshed, control, 3e-3, 5e-3)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("max abs error %.6g, relative RMS %.6g", gap.MaxAbsolute, gap.RelativeRMS)
		})
	}
}
