package main

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils"
)

type rotationTrace struct {
	rlwe.EvaluationKeySet
	rotations []uint64
}

func (trace *rotationTrace) GetGaloisKey(element uint64) (*rlwe.GaloisKey, error) {
	trace.rotations = append(trace.rotations, element)
	return trace.EvaluationKeySet.GetGaloisKey(element)
}

func TestFactoredRefreshAccessOrder(t *testing.T) {
	const logN = 10
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: logN, LogDefaultScale: 35,
		LogQ: []int{43, 50, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35},
		LogP: []int{51, 51, 51, 51}, Xs: ring.Ternary{H: 192},
	})
	if err != nil {
		t.Fatal(err)
	}
	secret := rlwe.NewKeyGenerator(params).GenSecretKeyNew()
	client := rlwe.NewDecryptor(params, secret)
	encoder := ckks.NewEncoder(params)
	for _, logSlots := range []int{4, 9} {
		t.Run(fmt.Sprint(logSlots), func(t *testing.T) {
			settings, err := bootstrapping.NewParametersFromLiteral(params, bootstrapping.ParametersLiteral{
				LogN: utils.Pointy(logN), LogSlots: utils.Pointy(logSlots), LogP: []int{56, 56, 56, 56, 56},
				CoeffsToSlotsFactorizationDepthAndLogScales: [][]int{{44}, {44}, {44}},
				SlotsToCoeffsFactorizationDepthAndLogScales: [][]int{{13, 14}, {54}},
				EphemeralSecretWeight:                       utils.Pointy(32),
			})
			if err != nil {
				t.Fatal(err)
			}
			keys, _, err := settings.GenEvaluationKeys(secret)
			if err != nil {
				t.Fatal(err)
			}
			trace := &rotationTrace{EvaluationKeySet: keys}
			engine, err := bootstrapping.NewEvaluatorWithKeySet(settings, keys, trace)
			if err != nil {
				t.Fatal(err)
			}
			trace.rotations = nil
			plain := ckks.NewPlaintext(params, 0)
			plain.LogDimensions.Cols = logSlots
			values := make([]float64, 1<<logSlots)
			for i := range values {
				values[i] = float64(i%13-6) / 128
			}
			if err := encoder.Encode(values, plain); err != nil {
				t.Fatal(err)
			}
			input, err := rlwe.NewEncryptor(params, secret).EncryptNew(plain)
			if err != nil {
				t.Fatal(err)
			}
			output, err := engine.Bootstrap(input)
			if err != nil {
				t.Fatal(err)
			}
			decoded := make([]float64, len(values))
			if err := encoder.Decode(client.DecryptNew(output), decoded); err != nil {
				t.Fatal(err)
			}
			for i, value := range decoded {
				if diff := value - values[i]; !(diff >= -2e-5 && diff <= 2e-5) {
					t.Fatalf("bootstrap output %d has error %.8g", i, diff)
				}
			}
			encoded, err := json.Marshal(trace.rotations)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("rotation_trace %d %d %s", logN, logSlots, encoded)
		})
	}
}
