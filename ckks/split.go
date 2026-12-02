package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"runtime/debug"
	"time"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type splitRequest struct {
	Tag          [4]byte
	Count, Steps uint32
}

var (
	splitTag   = [4]byte{'R', 'C', 'E', '1'}
	sessionTag = [4]byte{'R', 'C', 'E', '2'}
)

const maxPromptTokens = 32

func splitEvaluationKeys(params ckks.Parameters, secret *rlwe.SecretKey, packing channelPacking) *rlwe.MemEvaluationKeySet {
	keygen := rlwe.NewKeyGenerator(params)
	keys := rlwe.NewMemEvaluationKeySet(keygen.GenRelinearizationKeyNew(secret), keygen.GenGaloisKeysNew(blockGaloisElements(params), secret)...)
	if packing == wideChannelPacking {
		pairLevel := channelProjectionLevel
		for _, element := range projectionElements(params, blockWidth, int(packing), 1) {
			if _, exists := keys.GaloisKeys[element]; !exists {
				keys.GaloisKeys[element] = keygen.GenGaloisKeyNew(element, secret, rlwe.EvaluationKeyParameters{LevelQ: &pairLevel})
			}
		}
	}
	return keys
}

func packingForSplitKeys(params ckks.Parameters, keys *rlwe.MemEvaluationKeySet) channelPacking {
	for _, element := range projectionElements(params, blockWidth, int(wideChannelPacking), 1) {
		key := keys.GaloisKeys[element]
		if key == nil || key.LevelQ() < channelProjectionLevel || key.LevelP() != params.MaxLevelP() {
			return standardChannelPacking
		}
	}
	return wideChannelPacking
}

func writeSplitRequest(w *bufio.Writer, params ckks.Parameters, secret *rlwe.SecretKey, packing channelPacking, request splitRequest, inputs [][]float64) error {
	if err := binary.Write(w, binary.LittleEndian, request); err != nil {
		return err
	}
	keys := splitEvaluationKeys(params, secret, packing)
	if _, err := keys.WriteTo(w); err != nil {
		return fmt.Errorf("send residual evaluation keys: %w", err)
	}
	settings, err := bootstrapParameters(params, blockLogSlots)
	if err != nil {
		return err
	}
	bootstrapKeys, _, err := settings.GenEvaluationKeys(secret)
	if err != nil {
		return err
	}
	if _, err := bootstrapKeys.WriteTo(w); err != nil {
		return fmt.Errorf("send refresh evaluation keys: %w", err)
	}
	encoder, encryptor := ckks.NewEncoder(params), rlwe.NewEncryptor(params, secret)
	for _, input := range inputs {
		ct, err := encryptBlockInput(params, encoder, encryptor, input)
		if err != nil {
			return err
		}
		if _, err := ct.WriteTo(w); err != nil {
			return fmt.Errorf("send ciphertext: %w", err)
		}
	}
	return w.Flush()
}

func readBlockCiphertext(r *bufio.Reader, params ckks.Parameters) (*rlwe.Ciphertext, error) {
	return readBoundedCiphertext(r, params, blockLogSlots)
}

func evaluateSplit(models []string, profile blockProfile, device string, stream io.Reader, reply io.Writer) error {
	weights, err := readBlockWeights(models[0])
	if err != nil {
		return fmt.Errorf("read model block 0: %w", err)
	}
	params, err := profile.parameters()
	if err != nil {
		return err
	}
	settings, err := bootstrapParameters(params, blockLogSlots)
	if err != nil {
		return err
	}
	r := bufio.NewReaderSize(stream, 1<<20)
	var request splitRequest
	if err := binary.Read(r, binary.LittleEndian, &request); err != nil {
		return err
	}
	switch request.Tag {
	case splitTag:
		if request.Steps < 1 || request.Steps > 3 || request.Count < 1 || request.Count > 8*request.Steps {
			return fmt.Errorf("invalid fixed-prefix request dimensions")
		}
	case sessionTag:
		if request.Steps != request.Count || request.Count < 1 || request.Count > maxPromptTokens {
			return fmt.Errorf("invalid generation prompt length")
		}
	default:
		return fmt.Errorf("invalid encrypted evaluation request header")
	}
	var keys rlwe.MemEvaluationKeySet
	if _, err := keys.ReadFrom(r); err != nil {
		return fmt.Errorf("read residual evaluation keys: %w", err)
	}
	packing := packingForSplitKeys(params, &keys)
	var bootstrapKeys bootstrapping.EvaluationKeys
	if _, err := bootstrapKeys.ReadFrom(r); err != nil {
		return fmt.Errorf("read refresh evaluation keys: %w", err)
	}
	inputs := make([]*rlwe.Ciphertext, request.Count)
	for i := range inputs {
		inputs[i], err = readBlockCiphertext(r, params)
		if err != nil {
			return fmt.Errorf("read encrypted input %d: %w", i, err)
		}
	}
	if request.Tag == splitTag {
		if _, err := r.ReadByte(); err != io.EOF {
			return fmt.Errorf("unexpected trailing encrypted request data or read failure: %v", err)
		}
	}
	eval := ckks.NewEvaluator(params, &keys)
	boot, err := bootstrapping.NewEvaluator(settings, &bootstrapKeys)
	if err != nil {
		return err
	}
	gpus, closeGPUs, err := openBlockProjections(params, device, nil, packing)
	if err != nil {
		return err
	}
	defer closeGPUs()
	fmt.Fprintf(os.Stderr, "Using %d baby steps for paired channel projections\n", packing)
	model := splitModel{
		paths: models, params: params, eval: eval, boot: boot, gpus: gpus,
		states: make([]timeMixState, len(models)),
	}
	if err := model.apply(inputs, int(request.Steps), &weights); err != nil {
		return err
	}
	w := bufio.NewWriterSize(reply, 1<<20)
	if request.Tag == sessionTag {
		return model.continueSession(r, w, inputs[len(inputs)-1])
	}
	for i, ct := range inputs {
		if _, err := ct.WriteTo(w); err != nil {
			return fmt.Errorf("write encrypted output %d: %w", i, err)
		}
	}
	return w.Flush()
}

type splitModel struct {
	paths  []string
	params ckks.Parameters
	eval   *ckks.Evaluator
	boot   *bootstrapping.Evaluator
	gpus   map[int]*gpuProjection
	states []timeMixState
}

func (m *splitModel) apply(inputs []*rlwe.Ciphertext, steps int, firstWeights *blockWeights) error {
	for i, path := range m.paths {
		var weights blockWeights
		if i == 0 && firstWeights != nil {
			weights = *firstWeights
		} else {
			var err error
			weights, err = readBlockWeights(path)
			if err != nil {
				return fmt.Errorf("read model block %d: %w", i, err)
			}
		}
		block, err := prepareBlock(m.params, weights, m.gpus)
		if err != nil {
			return fmt.Errorf("prepare model block %d: %w", i, err)
		}
		block.eval, block.timeMix.eval, block.boot = m.eval, m.eval, m.boot
		state := m.states[i]
		for j, input := range inputs {
			if j > 0 && j%steps == 0 {
				state = timeMixState{}
			}
			previous := block.refreshCount
			result, err := block.step(input, state)
			if err != nil {
				return fmt.Errorf("block %d sample %d: %w", i, j, err)
			}
			state, inputs[j] = result.state, result.output
			fmt.Printf("Evaluated encrypted block %d for sample %d/%d (%d refreshes)\n", i, j+1, len(inputs), block.refreshCount-previous)
		}
		m.states[i] = state
	}
	return nil
}

func (m *splitModel) continueSession(r *bufio.Reader, w *bufio.Writer, output *rlwe.Ciphertext) error {
	frame := []*rlwe.Ciphertext{output}
	for {
		if _, err := frame[0].WriteTo(w); err != nil {
			return fmt.Errorf("write session output: %w", err)
		}
		if err := w.Flush(); err != nil {
			return err
		}
		if _, err := r.Peek(1); err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		input, err := readBlockCiphertext(r, m.params)
		if err != nil {
			return fmt.Errorf("read session input: %w", err)
		}
		frame[0] = input
		if err := m.apply(frame, 1, nil); err != nil {
			return err
		}
	}
}

type splitProcess struct {
	cmd    *exec.Cmd
	input  io.WriteCloser
	output io.ReadCloser
}

func startSplitProcess(launcher string, models []string, profile blockProfile, device string) (*splitProcess, error) {
	var cmd *exec.Cmd
	if launcher != "" {
		cmd = exec.Command(launcher)
	} else {
		executable, err := os.Executable()
		if err != nil {
			return nil, err
		}
		args := []string{"-evaluate", "-block-log-n", profile.String(), "-gpu", device}
		for _, path := range models {
			args = append(args, "-model", path)
		}
		cmd = exec.Command(executable, args...)
	}
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		stdin.Close()
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		stdin.Close()
		stdout.Close()
		return nil, err
	}
	return &splitProcess{cmd: cmd, input: stdin, output: stdout}, nil
}

func (p *splitProcess) close() {
	if p.cmd.ProcessState == nil {
		p.cmd.Process.Kill()
		p.cmd.Wait()
	}
	p.input.Close()
	p.output.Close()
}

func exerciseSplit(firstPath, lastPath string, models []string, profile blockProfile, packing channelPacking, device, report, headPath string, count int) error {
	first, err := readBlockFixture(firstPath)
	if err != nil {
		return err
	}
	last := first
	if firstPath != lastPath {
		last, err = readBlockFixture(lastPath)
		if err != nil {
			return err
		}
	}
	if first.steps != last.steps || first.sequences != last.sequences {
		return fmt.Errorf("incompatible client fixtures")
	}
	if count < 0 || count > len(first.samples) {
		return fmt.Errorf("sample count must be between 0 and %d", len(first.samples))
	}
	if count == 0 {
		count = len(first.samples)
	}
	var head clientHead
	var reference, predicted []greedyChoice
	if headPath != "" {
		reference, err = readGreedyReference(lastPath, last)
		if err != nil {
			return err
		}
		head, err = readClientHead(headPath)
		if err != nil {
			return err
		}
		predicted = make([]greedyChoice, count)
	}
	params, err := profile.parameters()
	if err != nil {
		return err
	}
	secret := rlwe.NewKeyGenerator(params).GenSecretKeyNew()
	started := time.Now()
	process, err := startSplitProcess("", models, profile, device)
	if err != nil {
		return err
	}
	defer process.close()
	inputs := make([][]float64, count)
	for i := range inputs {
		inputs[i] = first.samples[i].input
	}
	w := bufio.NewWriterSize(process.input, 1<<20)
	request := splitRequest{splitTag, uint32(count), uint32(first.steps)}
	if err := writeSplitRequest(w, params, secret, packing, request, inputs); err != nil {
		return err
	}
	if err := process.input.Close(); err != nil {
		return err
	}
	debug.FreeOSMemory()
	r := bufio.NewReaderSize(process.output, 1<<20)
	encoder, decryptor := ckks.NewEncoder(params), rlwe.NewDecryptor(params, secret)
	var worst valueError
	observed := make([]float64, blockWidth)
	for i, sample := range last.samples[:count] {
		out, err := readBlockCiphertext(r, params)
		if err != nil {
			return fmt.Errorf("read encrypted result %d: %w", i, err)
		}
		if err := encoder.Decode(decryptor.DecryptNew(out), observed); err != nil {
			return fmt.Errorf("decode encrypted result %d: %w", i, err)
		}
		gap, err := checkValues(observed, sample.output, 2e-3, 0.02)
		if err != nil {
			return fmt.Errorf("client verification %d: %w", i, err)
		}
		worst.MaxAbsolute = math.Max(worst.MaxAbsolute, gap.MaxAbsolute)
		worst.RelativeRMS = math.Max(worst.RelativeRMS, gap.RelativeRMS)
		if headPath != "" {
			choice, err := head.greedy(observed)
			if err != nil {
				return err
			}
			if choice.TokenID != reference[i].TokenID {
				return fmt.Errorf("client token %d: got %d, want %d", i, choice.TokenID, reference[i].TokenID)
			}
			predicted[i] = choice
		}
	}
	if _, err := r.ReadByte(); err != io.EOF {
		return fmt.Errorf("unexpected trailing evaluator reply data or read failure: %v", err)
	}
	if err := process.cmd.Wait(); err != nil {
		return fmt.Errorf("evaluator process: %w", err)
	}
	result := map[string]any{
		"layers": len(models), "steps": count, "values_checked": count * blockWidth,
		"first_fixture_sha256": first.digest, "last_fixture_sha256": last.digest,
		"error": worst, "separate_evaluator_process": true,
		"client_wall_seconds_including_key_setup": time.Since(started).Seconds(),
	}
	if headPath != "" {
		result["client_greedy_choices"] = predicted
	}
	return writeJSONReport(report, result)
}
