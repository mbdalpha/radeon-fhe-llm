package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
)

type parameterExposure struct {
	LogN                int      `json:"log_n"`
	SecretHammingWeight int      `json:"secret_hamming_weight"`
	ErrorSigma          float64  `json:"error_sigma"`
	Q                   []string `json:"q"`
	P                   []string `json:"p"`
	LogQP               float64  `json:"log_qp"`
}

type blockParameterReport struct {
	Name          string            `json:"name"`
	LogSlots      int               `json:"log_slots"`
	Residual      parameterExposure `json:"residual"`
	Bootstrap     parameterExposure `json:"bootstrap"`
	Encapsulation parameterExposure `json:"encapsulation"`
}

func describeExposure(params *rlwe.Parameters, weight int, q, p []uint64) (parameterExposure, error) {
	noise, ok := params.Xe().(ring.DiscreteGaussian)
	if !ok {
		return parameterExposure{}, fmt.Errorf("expected discrete Gaussian error distribution, got %T", params.Xe())
	}
	var logQP float64
	decimal := func(primes []uint64) []string {
		out := make([]string, len(primes))
		for i, prime := range primes {
			out[i] = strconv.FormatUint(prime, 10)
			logQP += math.Log2(float64(prime))
		}
		return out
	}
	qStrings, pStrings := decimal(q), decimal(p)
	return parameterExposure{
		LogN: params.LogN(), SecretHammingWeight: weight, ErrorSigma: noise.Sigma,
		Q: qStrings, P: pStrings, LogQP: logQP,
	}, nil
}

func writeBlockParameters(output io.Writer) error {
	profiles := []struct {
		name string
		logN int
	}{{"radeon_experimental", 15}, {"log_n_16_candidate", 16}}
	reports := make([]blockParameterReport, 0, len(profiles))
	for _, profile := range profiles {
		residual, err := blockParametersAtLogN(profile.logN)
		if err != nil {
			return err
		}
		settings, err := bootstrapParameters(residual, blockLogSlots)
		if err != nil {
			return err
		}
		rp := residual.GetRLWEParameters()
		bp := settings.BootstrappingParameters.GetRLWEParameters()
		residualExposure, err := describeExposure(rp, rp.XsHammingWeight(), rp.Q(), rp.P())
		if err != nil {
			return err
		}
		// In the same ring, Lattigo extends the residual secret for bootstrapping.
		bootstrapExposure, err := describeExposure(bp, rp.XsHammingWeight(), bp.Q(), bp.P())
		if err != nil {
			return err
		}
		// Lattigo v6.2.0 builds the key targeting the encapsulation secret at Q0 and P0.
		ephemeral, err := describeExposure(bp, settings.EphemeralSecretWeight, bp.Q()[:1], bp.P()[:1])
		if err != nil {
			return err
		}
		reports = append(reports, blockParameterReport{
			Name: profile.name, LogSlots: blockLogSlots, Residual: residualExposure,
			Bootstrap: bootstrapExposure, Encapsulation: ephemeral,
		})
	}
	encoder := json.NewEncoder(output)
	encoder.SetIndent("", "  ")
	return encoder.Encode(reports)
}
