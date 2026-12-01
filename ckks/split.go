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

var splitTag = [4]byte{'R', 'C', 'E', '1'}

func writeSplitRequest(stream io.Writer, params ckks.Parameters, secret *rlwe.SecretKey, samples []blockSample, steps int) error {
	w := bufio.NewWriterSize(stream, 1<<20)
	if err := binary.Write(w, binary.LittleEndian, splitRequest{splitTag, uint32(len(samples)), uint32(steps)}); err != nil {
		return err
	}
	keygen := rlwe.NewKeyGenerator(params)
	keys := rlwe.NewMemEvaluationKeySet(keygen.GenRelinearizationKeyNew(secret), keygen.GenGaloisKeysNew(blockGaloisElements(params), secret)...)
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
	for _, sample := range samples {
		ct, err := encryptBlockInput(params, encoder, encryptor, sample.input)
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
	ct := new(rlwe.Ciphertext)
	if _, err := ct.ReadFrom(r); err != nil {
		return nil, err
	}
	if ct.Degree() != 1 || ct.MetaData == nil || ct.N() != params.N() ||
		ct.Level() > params.MaxLevel() || ct.LogSlots() != blockLogSlots || !ct.IsNTT || !ct.IsBatched {
		return nil, fmt.Errorf("invalid block ciphertext dimensions or representation")
	}
	return ct, nil
}

func evaluateSplit(models []string, device string, stream io.Reader, reply io.Writer) error {
	weights, err := readBlockWeights(models[0])
	if err != nil {
		return fmt.Errorf("read model block 0: %w", err)
	}
	params, err := blockParameters()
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
	if request.Tag != splitTag || request.Steps < 1 || request.Steps > 3 ||
		request.Count < 1 || request.Count > 8*request.Steps {
		return fmt.Errorf("invalid encrypted evaluation request header")
	}
	var keys rlwe.MemEvaluationKeySet
	if _, err := keys.ReadFrom(r); err != nil {
		return fmt.Errorf("read residual evaluation keys: %w", err)
	}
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
	if _, err := r.ReadByte(); err != io.EOF {
		return fmt.Errorf("unexpected trailing encrypted request data or read failure: %v", err)
	}
	eval := ckks.NewEvaluator(params, &keys)
	boot, err := bootstrapping.NewEvaluator(settings, &bootstrapKeys)
	if err != nil {
		return err
	}
	gpus, closeGPUs, err := openBlockProjections(params, device, nil)
	if err != nil {
		return err
	}
	defer closeGPUs()
	for i, path := range models {
		if i > 0 {
			weights, err = readBlockWeights(path)
			if err != nil {
				return fmt.Errorf("read model block %d: %w", i, err)
			}
		}
		block, err := prepareBlock(params, weights, gpus)
		if err != nil {
			return fmt.Errorf("prepare model block %d: %w", i, err)
		}
		block.eval, block.timeMix.eval, block.boot = eval, eval, boot
		run, err := block.run(inputs, int(request.Steps), i)
		if err != nil {
			return err
		}
		for j := range inputs {
			inputs[j] = run.results[j].output
		}
	}
	w := bufio.NewWriterSize(reply, 1<<20)
	for i, ct := range inputs {
		if _, err := ct.WriteTo(w); err != nil {
			return fmt.Errorf("write encrypted output %d: %w", i, err)
		}
	}
	return w.Flush()
}

func exerciseSplit(firstPath, lastPath string, models []string, device, report, headPath string, count int) error {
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
	params, err := blockParameters()
	if err != nil {
		return err
	}
	secret := rlwe.NewKeyGenerator(params).GenSecretKeyNew()
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	args := []string{"-evaluate", "-gpu", device}
	for _, path := range models {
		args = append(args, "-model", path)
	}
	cmd := exec.Command(executable, args...)
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	defer stdin.Close()
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	defer stdout.Close()
	started := time.Now()
	if err := cmd.Start(); err != nil {
		return err
	}
	defer func() {
		if cmd.ProcessState == nil {
			cmd.Process.Kill()
			cmd.Wait()
		}
	}()
	if err := writeSplitRequest(stdin, params, secret, first.samples[:count], first.steps); err != nil {
		return err
	}
	if err := stdin.Close(); err != nil {
		return err
	}
	debug.FreeOSMemory()
	r := bufio.NewReaderSize(stdout, 1<<20)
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
	if err := cmd.Wait(); err != nil {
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
