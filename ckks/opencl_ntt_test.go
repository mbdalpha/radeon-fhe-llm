package main

import (
	"os"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func TestRadeonDecomposition(t *testing.T) {
	fixture := os.Getenv("RADEON_BLOCK_FIXTURE")
	device := os.Getenv("RADEON_TEST_GPU")
	if fixture == "" || device == "" {
		t.Skip("set RADEON_BLOCK_FIXTURE and RADEON_TEST_GPU for the device comparison")
	}
	f, err := readBlockFixture(fixture)
	if err != nil {
		t.Fatal(err)
	}
	params, err := defaultBlockProfile.parameters()
	if err != nil {
		t.Fatal(err)
	}
	secret, public := rlwe.NewKeyGenerator(params).GenKeyPairNew()
	keys := rlwe.NewKeyGenerator(params).GenGaloisKeyNew(params.GaloisElement(15), secret)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(nil, keys))
	gpu, err := openNTT(device, params)
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.close()
	encoder := ckks.NewEncoder(params)
	encryptor := rlwe.NewEncryptor(params, public)
	var checked, rotations int
	for _, level := range []int{timeOutputLevel, channelProjectionLevel, timeProjectionLevel} {
		for _, sample := range f.samples[:min(len(f.samples), 2)] {
			input, err := encryptBlockInput(params, encoder, encryptor, sample.timeNorm)
			if err != nil {
				t.Fatal(err)
			}
			eval.DropLevel(input, input.Level()-level)
			got, err := gpu.decompose(eval, input)
			if err != nil {
				t.Fatal(err)
			}
			qp := params.RingQP().AtLevel(level, params.MaxLevelP())
			want := make([]ringqp.Poly, len(got))
			for i := range want {
				want[i] = qp.NewPoly()
			}
			eval.DecomposeNTT(level, params.MaxLevelP(), params.PCount(), input.Value[1], true, want)
			for digit := range got {
				for _, basis := range []struct {
					got, want [][]uint64
					modulus   []uint64
				}{{got[digit].Q.Coeffs, want[digit].Q.Coeffs, params.Q()},
					{got[digit].P.Coeffs, want[digit].P.Coeffs, params.P()}} {
					for i, row := range basis.got {
						for j, word := range row {
							if word != basis.want[i][j]%basis.modulus[i] {
								t.Fatalf("level %d, digit %d, limb %d, coefficient %d: GPU %d, CPU %d", level, digit, i, j, word, basis.want[i][j])
							}
							checked++
						}
					}
				}
			}
			rotated := ckks.NewCiphertext(params, 1, level)
			if err := eval.AutomorphismHoisted(level, input, got, params.GaloisElement(15), rotated); err != nil {
				t.Fatal(err)
			}
			reference, err := eval.RotateNew(input, 15)
			if err != nil {
				t.Fatal(err)
			}
			if !reference.Equal(rotated) {
				t.Fatalf("level %d rotation differed after the GPU decomposition", level)
			}
			rotations++
		}
	}
	t.Logf("%s matched %d RNS coefficients and %d rotations of encrypted model activations", gpu.name, checked, rotations)
}
