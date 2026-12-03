package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/bits"
	"os"
	"strconv"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type rotation struct {
	Offset int `json:"offset"`
	Level  int `json:"input_level"`
}

type fixture struct {
	Degree int        `json:"degree"`
	Q      []string   `json:"q"`
	P      []string   `json:"p"`
	Plan   []rotation `json:"plan"`
}

type record struct {
	rotation
	FullBytes      int      `json:"full_key_bytes_at_target_degree"`
	TrimmedBytes   int      `json:"trimmed_key_bytes_at_target_degree"`
	MaxError       float64  `json:"max_abs_decrypted_error_at_degree_1024"`
	TargetMaxError *float64 `json:"max_abs_decrypted_error_at_target_degree,omitempty"`
}

func parseModuli(values []string) ([]uint64, error) {
	out := make([]uint64, len(values))
	for i, value := range values {
		var err error
		out[i], err = strconv.ParseUint(value, 10, 64)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func measure(f fixture, logN int) ([][2]int, []float64, error) {
	q, err := parseModuli(f.Q)
	if err != nil {
		return nil, nil, err
	}
	p, err := parseModuli(f.P)
	if err != nil {
		return nil, nil, err
	}
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: logN, Q: q, P: p, LogDefaultScale: 35, Xs: ring.Ternary{H: 192},
	})
	if err != nil {
		return nil, nil, err
	}
	keygen := rlwe.NewKeyGenerator(params)
	secret := keygen.GenSecretKeyNew()
	encoder := ckks.NewEncoder(params)
	enc := rlwe.NewEncryptor(params, secret)
	dec := rlwe.NewDecryptor(params, secret)
	values := make([]float64, params.MaxSlots())
	for i := range values {
		values[i] = float64((i*73+19)%257-128) / 512
	}
	sizes := make([][2]int, len(f.Plan))
	errors := make([]float64, len(f.Plan))
	for i, item := range f.Plan {
		shift := item.Offset * params.N() / f.Degree
		if shift == 0 {
			return nil, nil, fmt.Errorf("invalid rotation %d", item.Offset)
		}
		pt := ckks.NewPlaintext(params, item.Level)
		if err := encoder.Encode(values, pt); err != nil {
			return nil, nil, err
		}
		ct, err := enc.EncryptNew(pt)
		if err != nil {
			return nil, nil, err
		}
		for j, level := range []int{params.MaxLevelQ(), item.Level} {
			key := keygen.GenGaloisKeyNew(params.GaloisElement(shift), secret, rlwe.EvaluationKeyParameters{LevelQ: &level, Compressed: true})
			var wire bytes.Buffer
			var output io.Writer = &wire
			if logN == 9 {
				output = io.Discard
			}
			size, err := key.WriteTo(output)
			if err != nil || size != int64(key.BinarySize()) {
				return nil, nil, fmt.Errorf("serialized key size for %d: %d %v", shift, size, err)
			}
			sizes[i][j] = int(size)
			if logN == 9 {
				continue
			}
			var received rlwe.GaloisKey
			if _, err := received.ReadFrom(&wire); err != nil || wire.Len() != 0 {
				return nil, nil, fmt.Errorf("rotation key %d did not round-trip: %v", shift, err)
			}
			if err := received.Expand(params, nil); err != nil {
				return nil, nil, err
			}
			eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(nil, &received))
			rotated, err := eval.RotateNew(ct, shift)
			if err != nil {
				return nil, nil, err
			}
			if rotated.Level() != item.Level {
				return nil, nil, fmt.Errorf("rotation %d lowered level from %d to %d", shift, item.Level, rotated.Level())
			}
			got := make([]float64, len(values))
			if err := encoder.Decode(dec.DecryptNew(rotated), got); err != nil {
				return nil, nil, err
			}
			for k, value := range got {
				errors[i] = max(errors[i], math.Abs(value-values[(k+shift)%len(values)]))
			}
			if !(errors[i] < 2e-6) {
				return nil, nil, fmt.Errorf("rotation %d failed at level %d: %.9g", shift, level, errors[i])
			}
		}
	}
	return sizes, errors, nil
}

func sizeAt(fullDegree, small, medium int) int {
	if (medium-small)%512 != 0 {
		panic("serialized coefficient size is not affine in the ring dimension")
	}
	return medium + (fullDegree-1024)*(medium-small)/512
}

func run() error {
	checkTarget := flag.Bool("check-target", false, "also serialize and use both key variants at the target ring degree")
	flag.Parse()
	if flag.NArg() != 1 {
		return fmt.Errorf("provide the rotation plan JSON")
	}
	file, err := os.Open(flag.Arg(0))
	if err != nil {
		return err
	}
	defer file.Close()
	var input fixture
	if err := json.NewDecoder(file).Decode(&input); err != nil {
		return err
	}
	if input.Degree < 1024 || bits.OnesCount(uint(input.Degree)) != 1 {
		return fmt.Errorf("the target ring degree must be a power of two of at least 1024")
	}
	first, _, err := measure(input, 9)
	if err != nil {
		return err
	}
	second, errors, err := measure(input, 10)
	if err != nil {
		return err
	}
	rows := make([]record, len(input.Plan))
	saving := 0
	for i, rotation := range input.Plan {
		full := sizeAt(input.Degree, first[i][0], second[i][0])
		trim := sizeAt(input.Degree, first[i][1], second[i][1])
		if trim >= full {
			return fmt.Errorf("rotation %d did not get smaller", rotation.Offset)
		}
		rows[i] = record{rotation: rotation, FullBytes: full, TrimmedBytes: trim, MaxError: errors[i]}
		saving += full - trim
	}
	scope := "Serialize the two rotation key variants at degrees 512 and 1024. Check CKKS rotations at degree 1024. Calculate the wire saving at the target degree."
	if *checkTarget {
		actual, targetErrors, err := measure(input, bits.Len(uint(input.Degree))-1)
		if err != nil {
			return err
		}
		for i := range rows {
			if actual[i] != [2]int{rows[i].FullBytes, rows[i].TrimmedBytes} {
				return fmt.Errorf("target key sizes differ from the wire calculation for rotation %d: %v", rows[i].Offset, actual[i])
			}
			rows[i].TargetMaxError = &targetErrors[i]
		}
		scope = "Serialize both rotation key variants at degrees 512 and 1024. Confirm the calculated byte sizes and CKKS rotations at the target degree."
	}
	report := struct {
		Scope        string   `json:"scope"`
		TargetDegree int      `json:"target_ring_degree"`
		Rows         []record `json:"rotations"`
		SavedBytes   int      `json:"predicted_seeded_request_bytes_saved"`
	}{scope, input.Degree, rows, saving}
	writer := json.NewEncoder(os.Stdout)
	writer.SetIndent("", "  ")
	return writer.Encode(report)
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
