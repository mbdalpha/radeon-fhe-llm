package main

import (
	"bufio"
	"io"
	"os"
	"runtime/debug"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == "-evaluate" {
		main()
		return
	}
	os.Exit(m.Run())
}

func TestSplitSessionCarriesState(t *testing.T) {
	firstPath, lastPath := os.Getenv("RADEON_FIRST_FIXTURE"), os.Getenv("RADEON_FINAL_FIXTURE")
	firstModel, lastModel, device := os.Getenv("RADEON_FIRST_MODEL"), os.Getenv("RADEON_FINAL_MODEL"), os.Getenv("RADEON_TEST_GPU")
	if firstPath == "" || lastPath == "" || firstModel == "" || lastModel == "" || device == "" {
		t.Skip("set the two endpoint fixtures, weights-only models and GPU to test the encrypted session")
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
	process, err := startSplitProcess([]string{firstModel, lastModel}, profile, device)
	if err != nil {
		t.Fatal(err)
	}
	defer process.close()
	w := bufio.NewWriterSize(process.input, 1<<20)
	r := bufio.NewReaderSize(process.output, 1<<20)
	if err := writeSplitRequest(w, params, secret, splitRequest{sessionTag, 1, 1}, [][]float64{first.samples[0].input}); err != nil {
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
