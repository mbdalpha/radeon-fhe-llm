package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"runtime/debug"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func readPrompt(source io.Reader) ([]int, error) {
	const maxPromptBytes = 4096
	data, err := io.ReadAll(io.LimitReader(source, maxPromptBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxPromptBytes {
		return nil, fmt.Errorf("prompt JSON exceeds %d bytes", maxPromptBytes)
	}
	var tokens []int
	if err := json.Unmarshal(data, &tokens); err != nil {
		return nil, fmt.Errorf("read prompt token IDs: %w", err)
	}
	if len(tokens) == 0 || len(tokens) > maxPromptTokens {
		return nil, fmt.Errorf("provide 1 to %d prompt token IDs", maxPromptTokens)
	}
	for _, token := range tokens {
		if token < 0 || token >= headVocabulary {
			return nil, fmt.Errorf("prompt token ID is outside the checkpoint vocabulary")
		}
	}
	return tokens, nil
}

func generateSplit(launcher string, models []string, profile blockProfile, packing channelPacking, device, headPath string, count int, prompt io.Reader, replies io.Writer) error {
	tokens, err := readPrompt(prompt)
	if err != nil {
		return err
	}
	head, err := readClientHead(headPath)
	if err != nil {
		return err
	}
	inputs := make([][]float64, len(tokens))
	for i, token := range tokens {
		inputs[i] = head.embed(token)
	}
	params, err := profile.parameters()
	if err != nil {
		return err
	}
	secret := rlwe.NewKeyGenerator(params).GenSecretKeyNew()
	process, err := startSplitProcess(launcher, models, profile, device)
	if err != nil {
		return err
	}
	defer process.close()
	w := bufio.NewWriterSize(process.input, 1<<20)
	r := bufio.NewReaderSize(process.output, 1<<20)
	request := splitRequest{sessionTag, uint32(len(inputs)), uint32(len(inputs))}
	if err := writeSplitRequest(w, params, secret, packing, request, inputs); err != nil {
		return err
	}
	debug.FreeOSMemory()
	encoder := ckks.NewEncoder(params)
	encryptor := rlwe.NewEncryptor(params, secret)
	decryptor := rlwe.NewDecryptor(params, secret)
	output := json.NewEncoder(replies)
	hidden := make([]float64, blockWidth)
	for step := range count {
		final := step+1 == count
		result, err := readGenerationReply(process, r, params, final)
		if err != nil {
			return fmt.Errorf("read encrypted generation step %d: %w", step+1, err)
		}
		if err := encoder.Decode(decryptor.DecryptNew(result), hidden); err != nil {
			return err
		}
		choice, err := head.greedy(hidden)
		if err != nil {
			return err
		}
		if err := output.Encode(choice); err != nil {
			return err
		}
		if final {
			return nil
		}
		followup, err := encryptBlockInput(params, encoder, encryptor, head.embed(choice.TokenID))
		if err != nil {
			return err
		}
		if _, err := followup.WriteTo(w); err != nil {
			return fmt.Errorf("send encrypted generation step %d: %w", step+2, err)
		}
		if err := w.Flush(); err != nil {
			return err
		}
	}
	return nil
}

func readGenerationReply(process *splitProcess, r *bufio.Reader, params ckks.Parameters, final bool) (*rlwe.Ciphertext, error) {
	if final {
		if err := process.input.Close(); err != nil {
			return nil, fmt.Errorf("close evaluator input: %w", err)
		}
	}
	result, err := readBlockCiphertext(r, params)
	if err != nil || !final {
		return result, err
	}
	if _, err := r.ReadByte(); err != io.EOF {
		return nil, fmt.Errorf("unexpected trailing generation reply data or read failure: %v", err)
	}
	if err := process.cmd.Wait(); err != nil {
		return nil, fmt.Errorf("evaluator process: %w", err)
	}
	return result, nil
}
