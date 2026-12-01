package main

import (
	"fmt"
	"math"
	"math/bits"
	"strconv"
	"time"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

const rmsEpsilon = 1e-5

func rmsNormalize(eval *ckks.Evaluator, ct *rlwe.Ciphertext, gain []float64, approximation normPolynomial) (*rlwe.Ciphertext, error) {
	// Use an exact integer multiplier to keep small embedding variances away
	// from the CKKS rescale noise floor.
	amplification := math.Exp2(math.Max(0, math.Floor(-math.Log2(approximation.upper)/2)))
	amplified, err := eval.MulNew(ct, int64(amplification))
	if err != nil {
		return nil, err
	}
	square, err := multiplyRescale(eval, amplified, amplified)
	if err != nil {
		return nil, fmt.Errorf("square hidden state: %w", err)
	}
	if err := eval.InnerSum(square, 1, ct.Slots(), square); err != nil {
		return nil, fmt.Errorf("sum of squares: %w", err)
	}
	// Map (mean(x²) + epsilon) to [-1, 1] for the Chebyshev polynomial.
	span := approximation.upper - approximation.lower
	scaled, err := multiplyRescale(eval, square, 2/(span*amplification*amplification*float64(ct.Slots())))
	if err != nil {
		return nil, fmt.Errorf("scale mean square: %w", err)
	}
	if err := eval.Add(scaled, (2*rmsEpsilon-approximation.lower-approximation.upper)/span, scaled); err != nil {
		return nil, err
	}
	params := eval.GetParameters()
	coefficients := make([]float64, len(approximation.coefficients))
	for i, value := range approximation.coefficients {
		coefficients[i] = value / amplification
	}
	inverse := bignum.NewPolynomial(bignum.Chebyshev, coefficients, [2]float64{-1, 1})
	factor, err := polynomial.NewEvaluator(*params, eval).Evaluate(scaled, inverse, params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("inverse square root: %w", err)
	}
	weighted, err := multiplyRescale(eval, amplified, gain)
	if err != nil {
		return nil, fmt.Errorf("normalize gain: %w", err)
	}
	return multiplyRescale(eval, weighted, factor)
}

// blockProfile is the log2 ring degree of the block circuit.
type blockProfile int

const defaultBlockProfile blockProfile = 15

func (p blockProfile) String() string {
	return strconv.Itoa(int(p))
}

func (p *blockProfile) Set(value string) error {
	logN, err := strconv.Atoi(value)
	if err != nil || logN < 15 || logN > 16 {
		return fmt.Errorf("choose 15 or 16")
	}
	*p = blockProfile(logN)
	return nil
}

func (p blockProfile) parameters() (ckks.Parameters, error) {
	return blockParametersAtLogN(int(p))
}

func blockParametersAtLogN(logN int) (ckks.Parameters, error) {
	p := bootstrapping.N15QP768H192H32.SchemeParams
	p.LogN = logN
	if logN == 16 {
		p.LogP = []int{51, 51, 51, 51}
	}
	// At this ring degree, 25-bit NTT primes depart enough from 2^25
	// that successive rescalings skew the learned residual additions.
	p.LogDefaultScale = 35
	p.LogQ = []int{p.LogDefaultScale + 8, 50}
	for len(p.LogQ) < 12 {
		p.LogQ = append(p.LogQ, p.LogDefaultScale)
	}
	return ckks.NewParametersFromLiteral(p)
}

func bootstrapParameters(params ckks.Parameters, logSlots int) (bootstrapping.Parameters, error) {
	literal := bootstrapping.N15QP768H192H32.BootstrappingParams
	literal.LogN = utils.Pointy(params.LogN())
	literal.LogSlots = utils.Pointy(logSlots)
	if params.LogN() == 16 {
		// More auxiliary primes reduce the number of key-switching digits.
		literal.LogP = []int{61, 61, 61, 61, 61, 61}
	}
	return bootstrapping.NewParametersFromLiteral(params, literal)
}

func newBootstrapper(params ckks.Parameters, logSlots int, secret *rlwe.SecretKey) (*bootstrapping.Evaluator, int, error) {
	settings, err := bootstrapParameters(params, logSlots)
	if err != nil {
		return nil, 0, err
	}
	keys, _, err := settings.GenEvaluationKeys(secret)
	if err != nil {
		return nil, 0, err
	}
	evaluator, err := bootstrapping.NewEvaluator(settings, keys)
	return evaluator, keys.BinarySize(), err
}

func refreshCiphertext(eval *ckks.Evaluator, boot *bootstrapping.Evaluator, input *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	// With the compact modulus chain, refresh is accurate at level zero.
	// Match the scale while the last rescale prime is still available.
	ct := input.CopyNew()
	target := eval.GetParameters().DefaultScale()
	if !ct.Scale.Equal(target) {
		if ct.Level() == 0 {
			return nil, fmt.Errorf("cannot match the scale of a level-zero ciphertext")
		}
		eval.DropLevel(ct, ct.Level()-1)
		if err := eval.SetScale(ct, target); err != nil {
			return nil, fmt.Errorf("match refresh input scale: %w", err)
		}
	}
	eval.DropLevel(ct, ct.Level())
	return boot.Bootstrap(ct)
}

func encryptBlockInput(params ckks.Parameters, encoder *ckks.Encoder, encryptor *rlwe.Encryptor, input []float64) (*rlwe.Ciphertext, error) {
	pt := ckks.NewPlaintext(params, params.MaxLevel())
	pt.LogDimensions.Cols = bits.Len(uint(len(input))) - 1
	if err := encoder.Encode(input, pt); err != nil {
		return nil, err
	}
	return encryptor.EncryptNew(pt)
}

type valueError struct {
	MaxAbsolute float64 `json:"max_absolute"`
	RelativeRMS float64 `json:"relative_rms"`
}

func checkBlockValues(encoder *ckks.Encoder, client *rlwe.Decryptor, ct *rlwe.Ciphertext, expected []float64, maxAbsolute, maxRelative float64) (valueError, error) {
	observed := make([]float64, len(expected))
	if err := encoder.Decode(client.DecryptNew(ct), observed); err != nil {
		return valueError{}, err
	}
	return checkValues(observed, expected, maxAbsolute, maxRelative)
}

func checkValues(observed, expected []float64, maxAbsolute, maxRelative float64) (valueError, error) {
	var result valueError
	var errorSquared, targetSquared float64
	for i, value := range observed {
		gap := math.Abs(value - expected[i])
		if math.IsNaN(gap) || gap > maxAbsolute {
			return result, fmt.Errorf("channel %d got %.9g, expected %.9g, absolute tolerance %.9g", i, value, expected[i], maxAbsolute)
		}
		result.MaxAbsolute = math.Max(result.MaxAbsolute, gap)
		errorSquared += gap * gap
		targetSquared += expected[i] * expected[i]
	}
	if errorSquared > 0 {
		result.RelativeRMS = math.Sqrt(errorSquared / targetSquared)
	}
	if result.RelativeRMS > maxRelative {
		return result, fmt.Errorf("relative RMS error %.9g exceeds %.9g", result.RelativeRMS, maxRelative)
	}
	return result, nil
}

func exerciseNormalization(f blockFixture, profile blockProfile, report string, skipRefresh bool, count int) error {
	if count < 0 || count > len(f.samples) {
		return fmt.Errorf("sample count must be between 0 and %d", len(f.samples))
	}
	if count == 0 {
		count = len(f.samples)
	}
	params, err := profile.parameters()
	if err != nil {
		return err
	}
	keygen := rlwe.NewKeyGenerator(params)
	secret, public := keygen.GenKeyPairNew()
	keys := params.GaloisElementsForInnerSum(1, f.width)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(keygen.GenRelinearizationKeyNew(secret), keygen.GenGaloisKeysNew(keys, secret)...))
	encoder := ckks.NewEncoder(params)
	encryptor := rlwe.NewEncryptor(params, public)
	client := rlwe.NewDecryptor(params, secret)
	type check struct {
		site            string
		norm, refreshed *rlwe.Ciphertext
		expected        []float64
		seconds         float64
		level           int
	}
	checks := make([]check, 0, count*2)
	for sample, example := range f.samples[:count] {
		for i, row := range []struct {
			site                  string
			input, gain, expected []float64
		}{
			{site: "time_mix", input: example.input, gain: f.timeGain, expected: example.timeNorm},
			{site: "channel_mix", input: example.timeResidual, gain: f.channelGain, expected: example.channelNorm},
		} {
			ct, err := encryptBlockInput(params, encoder, encryptor, row.input)
			if err != nil {
				return err
			}
			normalized, err := rmsNormalize(eval, ct, row.gain, f.norms[i])
			if err != nil {
				return fmt.Errorf("%s normalization, sample %d: %w", row.site, sample, err)
			}
			checks = append(checks, check{site: row.site, norm: normalized, expected: row.expected, level: normalized.Level()})
		}
	}
	results := make([]map[string]any, 0, len(checks))
	for i, c := range checks {
		before, err := checkBlockValues(encoder, client, c.norm, c.expected, 2e-3, 5e-3)
		if err != nil {
			return fmt.Errorf("normalization %d: %w", i, err)
		}
		results = append(results, map[string]any{"site": c.site, "sample": i / 2, "before_level": c.level, "error": before})
	}
	payload := map[string]any{"fixture_sha256": f.digest, "residual_ring_degree": params.N(),
		"checked_values_before_refresh": len(checks) * f.width, "checks": results}
	if skipRefresh {
		return writeJSONReport(report, payload)
	}
	fmt.Println("Preparing ciphertext refresh keys")
	boot, keyBytes, err := newBootstrapper(params, bits.Len(uint(f.width))-1, secret)
	if err != nil {
		return fmt.Errorf("bootstrap setup: %w", err)
	}
	control, err := encryptBlockInput(params, encoder, encryptor, checks[0].expected)
	if err != nil {
		return err
	}
	eval.DropLevel(control, control.Level()-1)
	control, err = refreshCiphertext(eval, boot, control)
	if err != nil {
		return fmt.Errorf("refresh control: %w", err)
	}
	controlError, err := checkBlockValues(encoder, client, control, checks[0].expected, 3e-3, 5e-3)
	if err != nil {
		return fmt.Errorf("fresh ciphertext refresh control: %w", err)
	}
	payload["fresh_ciphertext_control_error"] = controlError
	fmt.Println("Verified refresh of a freshly encrypted control")
	for i := range checks {
		c := &checks[i]
		start := time.Now()
		c.refreshed, err = refreshCiphertext(eval, boot, c.norm)
		c.seconds = time.Since(start).Seconds()
		if err != nil {
			return fmt.Errorf("%s refresh, sample %d: %w", c.site, i/2, err)
		}
		if c.refreshed.Level() != params.MaxLevel() || c.refreshed.Level() <= c.level {
			return fmt.Errorf("refresh failed to restore the full level budget")
		}
	}
	for i, c := range checks {
		after, err := checkBlockValues(encoder, client, c.refreshed, c.expected, 3e-3, 5e-3)
		if err != nil {
			return fmt.Errorf("refresh %d: %w", i, err)
		}
		results[i]["after_level"], results[i]["refreshed_error"], results[i]["bootstrap_seconds"] =
			c.refreshed.Level(), after, c.seconds
	}
	payload["bootstrap_ring_degree"], payload["bootstrap_key_bytes"] = boot.BootstrappingParameters.N(), keyBytes
	payload["bootstrap_log_qp"], payload["checked_values_after_refresh"] = boot.BootstrappingParameters.LogQP(), len(checks)*f.width
	return writeJSONReport(report, payload)
}
