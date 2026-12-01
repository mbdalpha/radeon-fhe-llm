package main

import (
	"math"
	"os"
	"testing"
)

func TestClientHeadParity(t *testing.T) {
	headPath, fixturePath := os.Getenv("RADEON_HEAD"), os.Getenv("RADEON_FINAL_FIXTURE")
	if headPath == "" || fixturePath == "" {
		t.Skip("set RADEON_HEAD and RADEON_FINAL_FIXTURE to test the exported checkpoint readout")
	}
	fixture, err := readBlockFixture(fixturePath)
	if err != nil {
		t.Fatal(err)
	}
	reference, err := readGreedyReference(fixturePath, fixture)
	if err != nil {
		t.Fatal(err)
	}
	head, err := readClientHead(headPath)
	if err != nil {
		t.Fatal(err)
	}
	for i, sample := range fixture.samples {
		choice, err := head.greedy(sample.output)
		if err != nil {
			t.Fatal(err)
		}
		expected := reference[i]
		if choice.TokenID != expected.TokenID || math.Abs(choice.LogitMargin-expected.LogitMargin) > 1e-5 {
			t.Errorf("sample %d: got %+v, want %+v", i, choice, expected)
		}
	}
}
