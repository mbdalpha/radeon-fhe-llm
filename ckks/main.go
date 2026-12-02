package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"math/bits"
	"os"
	"runtime/pprof"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type projectionCase struct {
	weights     []float64
	bias        []float64
	slots       int
	x, expected [][]float64
	digest      string
}

func readCase(path string) (projectionCase, error) {
	var c projectionCase
	file, err := os.Open(path)
	if err != nil {
		return c, err
	}
	defer file.Close()
	digest := sha256.New()
	r := bufio.NewReader(io.TeeReader(file, digest))
	var h struct {
		Tag          [4]byte
		Width, Count uint32
	}
	if err := binary.Read(r, binary.LittleEndian, &h); err != nil {
		return c, err
	}
	version := string(h.Tag[:])
	if (version != "RCK1" && version != "RCK2") || h.Width < 2 || h.Width > 2048 ||
		h.Width&(h.Width-1) != 0 || h.Count == 0 || h.Count > 64 {
		return c, fmt.Errorf("invalid projection fixture magic or dimensions")
	}
	inputs := h.Width
	if version == "RCK2" {
		if err := binary.Read(r, binary.LittleEndian, &inputs); err != nil {
			return c, err
		}
		if inputs < 2 || inputs > h.Width || inputs&(inputs-1) != 0 {
			return c, fmt.Errorf("invalid packed projection input width")
		}
	}
	c.slots = int(h.Width)
	c.weights = make([]float64, int(h.Width*inputs))
	if err := binary.Read(r, binary.LittleEndian, c.weights); err != nil {
		return c, err
	}
	if version == "RCK2" {
		c.bias = make([]float64, h.Width)
		if err := binary.Read(r, binary.LittleEndian, c.bias); err != nil {
			return c, err
		}
	}
	c.x, c.expected = make([][]float64, h.Count), make([][]float64, h.Count)
	for width, matrix := range [][][]float64{c.x, c.expected} {
		columns := [2]uint32{inputs, h.Width}[width]
		for i := range matrix {
			matrix[i] = make([]float64, columns)
			if err := binary.Read(r, binary.LittleEndian, matrix[i]); err != nil {
				return c, err
			}
		}
	}
	if _, err := r.ReadByte(); err != io.EOF {
		return c, fmt.Errorf("unexpected trailing projection data or read failure: %v", err)
	}
	c.digest = fmt.Sprintf("%x", digest.Sum(nil))
	return c, nil
}

func exercise(path, device, report string, count int) error {
	input, err := readCase(path)
	if err != nil {
		return err
	}
	if count < 0 || count > len(input.x) {
		return fmt.Errorf("sample count must be between 0 and %d", len(input.x))
	}
	if count == 0 {
		count = len(input.x)
	}
	slots := input.slots
	baby := 1 << ((bits.Len(uint(len(input.x[0]))) - 1) / 2)
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: 13, LogQ: []int{55, 40, 40}, LogP: []int{55}, LogDefaultScale: 40,
	})
	if err != nil {
		return err
	}
	p, err := prepareProjection(params, input.weights, slots, baby, params.MaxLevel())
	if err != nil {
		return err
	}
	gpu, err := openGPU(device, params.N(), p.level+1, baby, 2*slots)
	if err != nil {
		return err
	}
	defer gpu.close()
	keys := rlwe.NewKeyGenerator(params)
	secret, public := keys.GenKeyPairNew()
	galois := p.galoisElements()
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(nil, keys.GenGaloisKeysNew(galois, secret)...))
	encoder := ckks.NewEncoder(params)
	encryptor, decryptor := rlwe.NewEncryptor(params, public), rlwe.NewDecryptor(params, secret)
	results := make([]projectionStats, 0, count)
	bias := make([]float64, slots)
	if input.bias != nil {
		for slot := range bias {
			bias[slot] = input.bias[p.outputIndex(slot)]
		}
	}
	packed := make([]float64, slots)
	maxError, maxReference := 0.0, 0.0
	for index, x := range input.x[:count] {
		pt := ckks.NewPlaintext(params, params.MaxLevel())
		pt.LogDimensions.Cols = bits.Len(uint(slots)) - 1
		for slot := range packed {
			packed[slot] = x[slot/p.stride]
		}
		if err := encoder.Encode(packed, pt); err != nil {
			return err
		}
		encrypted, err := encryptor.EncryptNew(pt)
		if err != nil {
			return err
		}
		out, stats, err := p.apply(encrypted, eval, gpu, true)
		if err != nil {
			return fmt.Errorf("sample %d: %w", index, err)
		}
		if out.Level() != pt.Level()-1 {
			return fmt.Errorf("projection did not consume exactly one level")
		}
		if input.bias != nil {
			if err := eval.Add(out, bias, out); err != nil {
				return fmt.Errorf("projection bias: %w", err)
			}
		}
		results = append(results, stats)
		decoded := make([]float64, slots)
		if err := encoder.Decode(decryptor.DecryptNew(out), decoded); err != nil {
			return err
		}
		for i, observed := range decoded {
			expected := input.expected[index][p.outputIndex(i)]
			if gap := math.Abs(observed - expected); math.IsNaN(gap) || gap > 1e-5 {
				return fmt.Errorf("sample %d slot %d: observed %.8g, expected %.8g", index, i, observed, expected)
			} else if gap > maxError {
				maxError = gap
			}
			maxReference = math.Max(maxReference, math.Abs(expected))
		}
		fmt.Printf("Sample %d/%d matched %d decoded slots and %d RNS coefficients\n", index+1, count, slots, stats.Coefficients)
	}
	payload := map[string]any{"gpu": gpu.name, "projection_sha256": input.digest, "ring_degree": params.N(),
		"projection_width": slots, "rns_limbs": p.level + 1, "samples": count, "groups": len(p.diagonals),
		"projection_input_width": p.inputs, "plaintext_diagonal_count": p.inputs,
		"diagonal_polynomial_words_per_limb": 2 * slots,
		"baby_rotations":                     baby, "galois_key_count": len(galois), "decoded_slots": slots * count,
		"max_absolute_error": maxError, "max_reference_magnitude": maxReference, "projections": results}
	return writeJSONReport(report, payload)
}

func writeJSONReport(report string, payload any) error {
	out, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(report, append(out, '\n'), 0o644)
}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	fixture := flag.String("fixture", "", "RCK1 or RCK2 pretrained projection fixture")
	device := flag.String("gpu", "RX 5700 XT", "unique substring of the target OpenCL GPU name")
	report := flag.String("report", "projection.json", "write verification results to this path")
	parameters := flag.Bool("parameters", false, "print block CKKS parameters without generating keys")
	profile := flag.String("cpuprofile", "", "record a Go CPU profile to this path")
	count := flag.Int("count", 0, "verify this many fixture vectors; zero verifies all")
	timeMix := flag.String("time-mix", "", "RCS1 recurrent time-mix fixture")
	norm := flag.String("normalization", "", "verify RMS normalization and refresh on an RCB1 block fixture")
	skipRefresh := flag.Bool("skip-refresh", false, "verify normalization without generating refresh keys")
	var blockPaths, modelPaths []string
	flag.Func("block", "RCB1 verification fixture; with -model, pass the first and last fixtures", func(path string) error {
		blockPaths = append(blockPaths, path)
		return nil
	})
	flag.Func("model", "weights-only RCW1 block; repeat in checkpoint order", func(path string) error {
		modelPaths = append(modelPaths, path)
		return nil
	})
	evaluate := flag.Bool("evaluate", false, "evaluate an encrypted request on stdin and write ciphertexts to stdout")
	head := flag.String("head", "", "RCH1 client vocabulary weights for split evaluation")
	generate := flag.Int("generate", 0, "generate this many tokens from prompt token IDs read as JSON on stdin")
	widePacking := flag.Bool("wide-channel-packing", false, "send extra rotation keys for 64-step paired projections in split evaluation or generation")
	launcher := flag.String("evaluator-launcher", "", "with -generate, start this executable without arguments as the evaluator instead of passing -model blocks")
	channelOnly := flag.Bool("channel-only", false, "verify only channel mixing from encrypted reference inputs")
	gpuNTT := flag.Bool("gpu-ntt", false, "run the forward transforms for hoisted block rotations on OpenCL")
	blockLogN := defaultBlockProfile
	flag.Var(&blockLogN, "block-log-n", "base-2 logarithm of the block circuit ring degree (15 or experimental 16)")
	flag.Parse()
	if *launcher != "" && (*generate <= 0 || *parameters || *evaluate) {
		return fmt.Errorf("-evaluator-launcher applies only to -generate")
	}
	packing := standardChannelPacking
	if *widePacking {
		if *parameters || *evaluate || *generate == 0 && len(modelPaths) == 0 {
			return fmt.Errorf("-wide-channel-packing applies only to split evaluation or generation clients")
		}
		packing = wideChannelPacking
	}
	if *parameters {
		return writeBlockParameters(os.Stdout)
	}
	stopProfile, err := startCPUProfile(*profile)
	if err != nil {
		return err
	}
	defer stopProfile()
	if *evaluate {
		if len(modelPaths) == 0 || len(blockPaths) != 0 || *head != "" || *generate != 0 {
			return fmt.Errorf("-evaluate takes only weights-only -model blocks")
		}
		reply := os.Stdout
		os.Stdout = os.Stderr
		return evaluateSplit(modelPaths, blockLogN, *device, os.Stdin, reply)
	}
	if *generate != 0 {
		models := checkpointLayers
		if *launcher != "" {
			models = 0
		}
		if *generate < 0 || len(modelPaths) != models || *head == "" || len(blockPaths) != 0 ||
			*channelOnly || *gpuNTT {
			return fmt.Errorf("-generate requires a positive count, a client head, and either %d model blocks or -evaluator-launcher", checkpointLayers)
		}
		return generateSplit(*launcher, modelPaths, blockLogN, packing, *device, *head, *generate, os.Stdin, os.Stdout)
	}
	if *head != "" && len(modelPaths) != checkpointLayers {
		return fmt.Errorf("-head requires %d weights-only -model blocks", checkpointLayers)
	}
	if len(modelPaths) > 0 {
		endpoints := min(2, len(modelPaths))
		if len(blockPaths) != endpoints || *channelOnly || *gpuNTT {
			return fmt.Errorf("split verification takes %d endpoint -block fixtures and the full block circuit", endpoints)
		}
		return exerciseSplit(blockPaths[0], blockPaths[len(blockPaths)-1], modelPaths, blockLogN, packing, *device, *report, *head, *count)
	}
	if len(blockPaths) > 0 {
		fixtures := make([]blockFixture, len(blockPaths))
		for i, path := range blockPaths {
			fixtures[i], err = readBlockFixture(path)
			if err != nil {
				return err
			}
		}
		return exerciseBlocks(fixtures, blockLogN, *device, *report, *count, *channelOnly, *gpuNTT)
	}
	if *norm != "" {
		f, err := readBlockFixture(*norm)
		if err != nil {
			return err
		}
		return exerciseNormalization(f, blockLogN, *report, *skipRefresh, *count)
	}
	if blockLogN != defaultBlockProfile {
		return fmt.Errorf("-block-log-n applies only to block, normalization, split and generation runs")
	}
	if *timeMix != "" {
		return exerciseTimeMix(*timeMix, *device, *report)
	}
	return exercise(*fixture, *device, *report, *count)
}

func startCPUProfile(path string) (func(), error) {
	if path == "" {
		return func() {}, nil
	}
	file, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	if err := pprof.StartCPUProfile(file); err != nil {
		file.Close()
		return nil, err
	}
	return func() {
		pprof.StopCPUProfile()
		file.Close()
	}, nil
}
