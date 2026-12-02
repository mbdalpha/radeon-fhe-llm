package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/buffer"
)

// readBoundedCiphertext accepts the Lattigo v6.2 ciphertext wire format.
// The session parameters bound every coefficient allocation before reading it.
func readBoundedCiphertext(r *bufio.Reader, params ckks.Parameters, logSlots int) (*rlwe.Ciphertext, error) {
	metadata, err := readCiphertextMetadata(r, logSlots)
	if err != nil {
		return nil, err
	}

	var components, limbs uint64
	if _, err := buffer.ReadUint64(r, &components); err != nil {
		return nil, err
	}
	if components != 2 {
		return nil, fmt.Errorf("block ciphertext requires two components")
	}
	if _, err := buffer.ReadUint64(r, &limbs); err != nil {
		return nil, err
	}
	if limbs == 0 || limbs > uint64(params.QCount()) {
		return nil, fmt.Errorf("block ciphertext has an invalid modulus count")
	}

	ct := ckks.NewCiphertext(params, 1, int(limbs)-1)
	ct.MetaData = metadata
	for i, polynomial := range ct.Value {
		if i != 0 {
			var count uint64
			if _, err := buffer.ReadUint64(r, &count); err != nil {
				return nil, err
			}
			if count != limbs {
				return nil, fmt.Errorf("block ciphertext components have different modulus counts")
			}
		}
		for _, row := range polynomial.Coeffs {
			var degree uint64
			if _, err := buffer.ReadUint64(r, &degree); err != nil {
				return nil, err
			}
			if degree != uint64(params.N()) {
				return nil, fmt.Errorf("block ciphertext row has the wrong ring degree")
			}
			if _, err := buffer.ReadUint64Slice(r, row); err != nil {
				return nil, err
			}
		}
	}
	return ct, nil
}

func readCiphertextMetadata(r *bufio.Reader, logSlots int) (*rlwe.MetaData, error) {
	present, err := r.ReadByte()
	if err != nil {
		return nil, err
	}
	if present != 1 {
		return nil, fmt.Errorf("block ciphertext requires metadata")
	}
	var metadata rlwe.MetaData
	encoded := make([]byte, metadata.BinarySize())
	if _, err := io.ReadFull(r, encoded); err != nil {
		return nil, err
	}
	var wire struct {
		PlaintextMetaData struct {
			Scale struct{ Value, Mod string }
		}
	}
	if err := json.Unmarshal(encoded, &wire); err != nil {
		return nil, err
	}
	scale := wire.PlaintextMetaData.Scale
	unmodded := fmt.Sprintf("%.*e", rlwe.ScalePrecisionLog10, 0.0)
	value, err := strconv.ParseFloat(scale.Value, 64)
	if err != nil || !(value > 0) || math.IsInf(value, 0) || scale.Mod != unmodded {
		return nil, fmt.Errorf("block ciphertext requires a finite positive CKKS scale")
	}
	if err := metadata.UnmarshalBinary(encoded); err != nil {
		return nil, err
	}
	if metadata.Scale.Value.Sign() <= 0 || metadata.LogDimensions.Rows != 0 || metadata.LogDimensions.Cols != logSlots ||
		!metadata.IsNTT || !metadata.IsBatched {
		return nil, fmt.Errorf("invalid block ciphertext dimensions or representation")
	}
	return &metadata, nil
}
