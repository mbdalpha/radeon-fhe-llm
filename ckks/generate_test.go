package main

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime/debug"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == "-evaluate" || os.Getenv("RADEON_CKKS_MAIN") != "" {
		main()
		return
	}
	os.Exit(m.Run())
}

func TestSplitSessionCarriesState(t *testing.T) {
	firstPath, lastPath := os.Getenv("RADEON_FIRST_FIXTURE"), os.Getenv("RADEON_FINAL_FIXTURE")
	firstModel, lastModel, device := os.Getenv("RADEON_FIRST_MODEL"), os.Getenv("RADEON_FINAL_MODEL"), os.Getenv("RADEON_TEST_GPU")
	launcher := os.Getenv("RADEON_EVALUATOR_LAUNCHER")
	if firstPath == "" || lastPath == "" || launcher == "" && (firstModel == "" || lastModel == "" || device == "") {
		t.Skip("set the two endpoint fixtures and either the weights-only models and GPU or an evaluator launcher to test the encrypted session")
	}
	first, err := readBlockFixture(firstPath)
	if err != nil {
		t.Fatal(err)
	}
	last, err := readBlockFixture(lastPath)
	if err != nil {
		t.Fatal(err)
	}
	profile := defaultBlockProfile
	if logN := os.Getenv("RADEON_BLOCK_LOG_N"); logN != "" {
		if err := profile.Set(logN); err != nil {
			t.Fatalf("RADEON_BLOCK_LOG_N: %v", err)
		}
	}
	params, err := profile.parameters()
	if err != nil {
		t.Fatal(err)
	}
	secret := rlwe.NewKeyGenerator(params).GenSecretKeyNew()
	process, err := startSplitProcess(launcher, []string{firstModel, lastModel}, profile, device)
	if err != nil {
		t.Fatal(err)
	}
	defer process.close()
	w := bufio.NewWriterSize(process.input, 1<<20)
	r := bufio.NewReaderSize(process.output, 1<<20)
	packing := standardChannelPacking
	if os.Getenv("RADEON_WIDE_CHANNEL_PACKING") == "1" {
		packing = wideChannelPacking
	}
	if err := writeSplitRequest(w, params, secret, packing, splitRequest{sessionTag, 1, 1}, [][]float64{first.samples[0].input}); err != nil {
		t.Fatal(err)
	}
	debug.FreeOSMemory()
	encoder := ckks.NewEncoder(params)
	encryptor := rlwe.NewEncryptor(params, secret)
	decryptor := rlwe.NewDecryptor(params, secret)
	for step := range 2 {
		if step > 0 {
			in, err := encryptBlockInput(params, encoder, encryptor, first.samples[step].input)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := in.WriteTo(w); err != nil {
				t.Fatal(err)
			}
			if err := w.Flush(); err != nil {
				t.Fatal(err)
			}
		}
		out, err := readBlockCiphertext(r, params)
		if err != nil {
			t.Fatal(err)
		}
		gap, err := checkBlockValues(encoder, decryptor, out, last.samples[step].output, 5e-5, 0.002)
		if err != nil {
			t.Fatalf("frame %d: %v", step+1, err)
		}
		t.Logf("frame %d matched %d hidden values within %.3g", step+1, blockWidth, gap.MaxAbsolute)
	}
	if err := process.input.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := r.ReadByte(); err != io.EOF {
		t.Fatalf("expected end of evaluator response, got %v", err)
	}
	if err := process.cmd.Wait(); err != nil {
		t.Fatal(err)
	}
}

func TestWideChannelPackingRequiresClient(t *testing.T) {
	for _, mode := range []string{"-evaluate", "-parameters", "-block=unused.bin"} {
		t.Run(mode, func(t *testing.T) {
			cmd := exec.Command(os.Args[0], mode, "-wide-channel-packing")
			cmd.Env = append(os.Environ(), "RADEON_CKKS_MAIN=1")
			output, err := cmd.CombinedOutput()
			if err == nil || !bytes.Contains(output, []byte("-wide-channel-packing applies only to split evaluation or generation clients")) {
				t.Fatalf("expected the CLI to reject packing for %s, got %v\n%s", mode, err, output)
			}
		})
	}
}

func TestGenerationFinalReplyRequiresEvaluatorExit(t *testing.T) {
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: blockLogSlots + 1, LogQ: []int{40}, LogDefaultScale: 30,
	})
	if err != nil {
		t.Fatal(err)
	}
	ct := ckks.NewCiphertext(params, 1, 0)
	ct.Value[0].Coeffs[0][0] = 42
	encoded, err := ct.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	reply, launcher := filepath.Join(dir, "reply"), filepath.Join(dir, "launcher")
	if err := os.WriteFile(reply, encoded, 0o600); err != nil {
		t.Fatal(err)
	}
	const script = `#!/bin/sh
set -eu
if [ "$TEST_FINAL_MODE" = continuation ]; then
    cat "$TEST_FINAL_REPLY"
    IFS= read -r line
    test "$line" = follow-up
fi
if IFS= read -r extra; then exit 91; fi
cat "$TEST_FINAL_REPLY"
case "$TEST_FINAL_MODE" in
    failed) exit 42 ;;
    trailing) printf x ;;
esac
`
	if err := os.WriteFile(launcher, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("TEST_FINAL_REPLY", reply)
	for _, mode := range []string{"single", "continuation", "failed", "trailing"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv("TEST_FINAL_MODE", mode)
			process, err := startSplitProcess(launcher, nil, defaultBlockProfile, "")
			if err != nil {
				t.Fatal(err)
			}
			defer process.close()
			r := bufio.NewReader(process.output)
			if mode == "continuation" {
				first, err := readGenerationReply(process, r, params, false)
				if err != nil || first.Value[0].Coeffs[0][0] != 42 {
					t.Fatalf("failed to receive an intermediate reply: %v", err)
				}
				if _, err := io.WriteString(process.input, "follow-up\n"); err != nil {
					t.Fatal(err)
				}
			}
			final, err := readGenerationReply(process, r, params, true)
			switch mode {
			case "failed":
				var exit *exec.ExitError
				if final != nil || !errors.As(err, &exit) || exit.ExitCode() != 42 {
					t.Fatalf("returned an unconfirmed final reply or wrong failure: %v", err)
				}
			case "trailing":
				if final != nil || err == nil {
					t.Fatal("accepted an evaluator stream with trailing data")
				}
			default:
				if err != nil || final.Value[0].Coeffs[0][0] != 42 {
					t.Fatalf("failed to receive the final reply after closing evaluation: %v", err)
				}
			}
		})
	}
}

func TestEvaluatorLauncherRejections(t *testing.T) {
	launcher := filepath.Join(t.TempDir(), "launcher")
	models := make([]string, 0, 2*checkpointLayers)
	for range checkpointLayers {
		models = append(models, "-model", "block.bin")
	}
	generate := []string{"-generate", "1", "-head", "head.bin"}
	for name, args := range map[string][]string{
		"launcher with models":  append(append([]string{"-evaluator-launcher", launcher}, generate...), models...),
		"no launcher or models": generate,
		"split verification":    {"-evaluator-launcher", launcher, "-model", "block.bin", "-block", "fixture.bin"},
		"evaluator side":        {"-evaluate", "-evaluator-launcher", launcher, "-model", "block.bin"},
		"parameter report":      {"-parameters", "-evaluator-launcher", launcher, "-generate", "1"},
	} {
		t.Run(name, func(t *testing.T) {
			cmd := exec.Command(os.Args[0], args...)
			cmd.Env = append(os.Environ(), "RADEON_CKKS_MAIN=1")
			output, err := cmd.CombinedOutput()
			var exit *exec.ExitError
			if !errors.As(err, &exit) || !bytes.Contains(output, []byte("-evaluator-launcher")) {
				t.Fatalf("expected a launcher usage error, got %v: %s", err, output)
			}
		})
	}
}
