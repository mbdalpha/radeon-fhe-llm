package main

import (
	"bufio"
	"bytes"
	"math"
	"testing"
	"testing/iotest"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func ciphertextTestParameters(t *testing.T) ckks.Parameters {
	t.Helper()
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: 12, LogQ: []int{45, 35, 35}, LogDefaultScale: 35,
	})
	if err != nil {
		t.Fatal(err)
	}
	return params
}

func TestBoundedCiphertextReadsConsecutiveNativeFrames(t *testing.T) {
	const logSlots = 10
	params := ciphertextTestParameters(t)
	secret := rlwe.NewKeyGenerator(params).GenSecretKeyNew()
	encoder := ckks.NewEncoder(params)
	encryptor := rlwe.NewEncryptor(params, secret)
	decryptor := rlwe.NewDecryptor(params, secret)
	var wire bytes.Buffer
	writer := bufio.NewWriter(&wire)
	expected := [][]float64{{0.25, -0.5, 0.75}, {-0.25, 0.625, 0.5}}
	for i, level := range []int{0, params.MaxLevel()} {
		pt := ckks.NewPlaintext(params, level)
		pt.LogDimensions.Cols = logSlots
		if i == 1 {
			pt.Scale = pt.Scale.Mul(rlwe.NewScale(1.015625))
		}
		if err := encoder.Encode(expected[i], pt); err != nil {
			t.Fatal(err)
		}
		ct, err := encryptor.EncryptNew(pt)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ct.WriteTo(writer); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Flush(); err != nil {
		t.Fatal(err)
	}

	reader := bufio.NewReaderSize(iotest.HalfReader(&wire), 1024)
	for i, values := range expected {
		ct, err := readBoundedCiphertext(reader, params, logSlots)
		if err != nil {
			t.Fatalf("frame %d: %v", i+1, err)
		}
		if ct.Level() != i*params.MaxLevel() {
			t.Fatalf("frame %d has level %d", i+1, ct.Level())
		}
		actual := make([]float64, len(values))
		if err := encoder.Decode(decryptor.DecryptNew(ct), actual); err != nil {
			t.Fatal(err)
		}
		for slot, want := range values {
			if gap := math.Abs(actual[slot] - want); math.IsNaN(gap) || gap > 1e-6 {
				t.Fatalf("frame %d slot %d: got %.9g, want %.9g", i+1, slot, actual[slot], want)
			}
		}
	}
	if reader.Buffered() != 0 || wire.Len() != 0 {
		t.Fatal("a native frame left unread bytes")
	}
}

func TestBoundedCiphertextRejectsFramesOutsideTheSessionShape(t *testing.T) {
	const logSlots = 10
	params := ciphertextTestParameters(t)
	cases := []struct {
		name   string
		change func(*rlwe.Ciphertext)
	}{
		{"missing metadata", func(ct *rlwe.Ciphertext) { ct.MetaData = nil }},
		{"nonpositive scale", func(ct *rlwe.Ciphertext) { ct.Scale = rlwe.NewScale(0) }},
		{"wrong logical dimensions", func(ct *rlwe.Ciphertext) {
			ct.LogDimensions = ring.Dimensions{Rows: 1, Cols: logSlots - 1}
		}},
		{"component count", func(ct *rlwe.Ciphertext) { ct.Value = ct.Value[:1] }},
		{"different modulus counts", func(ct *rlwe.Ciphertext) { ct.Value[1].Coeffs = ct.Value[1].Coeffs[:1] }},
		{"different row size", func(ct *rlwe.Ciphertext) { ct.Value[1].Coeffs[0] = ct.Value[1].Coeffs[0][:params.N()/2] }},
	}
	for _, trial := range cases {
		t.Run(trial.name, func(t *testing.T) {
			ct := ckks.NewCiphertext(params, 1, params.MaxLevel())
			ct.LogDimensions.Cols = logSlots
			trial.change(ct)
			frame, err := ct.MarshalBinary()
			if err != nil {
				t.Fatal(err)
			}
			if result, err := readBoundedCiphertext(bufio.NewReader(bytes.NewReader(frame)), params, logSlots); err == nil || result != nil {
				t.Fatal("accepted a ciphertext outside the negotiated shape")
			}
		})
	}
}
