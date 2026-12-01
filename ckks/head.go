package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
)

const (
	checkpointLayers = 24
	headVocabulary   = 50277
)

type clientHead struct {
	gain    []float32
	weights []float32
}

func readClientHead(path string) (clientHead, error) {
	var head clientHead
	file, err := os.Open(path)
	if err != nil {
		return head, err
	}
	defer file.Close()
	reader := bufio.NewReaderSize(file, 64<<10)
	var header struct {
		Tag               [4]byte
		Width, Vocabulary uint32
	}
	if err := binary.Read(reader, binary.LittleEndian, &header); err != nil {
		return head, err
	}
	if string(header.Tag[:]) != "RCH1" || header.Width != blockWidth || header.Vocabulary != headVocabulary {
		return head, fmt.Errorf("invalid RCH1 magic or dimensions")
	}
	head.gain = make([]float32, blockWidth)
	head.weights = make([]float32, blockWidth*headVocabulary)
	if err := binary.Read(reader, binary.LittleEndian, head.gain); err != nil {
		return head, err
	}
	for start := 0; start < len(head.weights); start += blockWidth {
		if err := binary.Read(reader, binary.LittleEndian, head.weights[start:start+blockWidth]); err != nil {
			return head, err
		}
	}
	if _, err := reader.ReadByte(); err != io.EOF {
		return head, fmt.Errorf("unexpected trailing head data or read failure: %v", err)
	}
	return head, nil
}

type greedyChoice struct {
	TokenID     int     `json:"token_id"`
	LogitMargin float64 `json:"logit_margin"`
}

func (h clientHead) embed(token int) []float64 {
	row := h.weights[token*blockWidth : (token+1)*blockWidth]
	hidden := make([]float64, blockWidth)
	for i, weight := range row {
		hidden[i] = float64(weight)
	}
	return hidden
}

func (h clientHead) greedy(hidden []float64) (greedyChoice, error) {
	var squareSum float64
	for _, value := range hidden {
		squareSum += value * value
	}
	inverseRMS := 1 / math.Sqrt(squareSum/blockWidth+rmsEpsilon)
	normalized := make([]float64, blockWidth)
	for i, value := range hidden {
		normalized[i] = float64(h.gain[i]) * value * inverseRMS
	}
	best, second := math.Inf(-1), math.Inf(-1)
	var token int
	for i := range headVocabulary {
		row := h.weights[i*blockWidth : (i+1)*blockWidth]
		var score float64
		for j, weight := range row {
			score += float64(weight) * normalized[j]
		}
		if !isFinite(score) {
			return greedyChoice{}, fmt.Errorf("non-finite logit at token %d", i)
		}
		if score > best {
			token, best, second = i, score, best
		} else if score > second {
			second = score
		}
	}
	return greedyChoice{TokenID: token, LogitMargin: best - second}, nil
}

func isFinite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

func readGreedyReference(fixturePath string, fixture blockFixture) ([]greedyChoice, error) {
	path := strings.TrimSuffix(fixturePath, filepath.Ext(fixturePath)) + ".json"
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var reference struct {
		Digest     string         `json:"fixture_sha256"`
		BlockIndex int            `json:"block_index"`
		Choices    []greedyChoice `json:"greedy_reference"`
	}
	if err := json.Unmarshal(data, &reference); err != nil {
		return nil, err
	}
	if reference.Digest != fixture.digest || reference.BlockIndex != checkpointLayers-1 ||
		len(reference.Choices) != len(fixture.samples) {
		return nil, fmt.Errorf("greedy references differ from the final block fixture")
	}
	return reference.Choices, nil
}
