package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

type normPolynomial struct {
	lower, upper float64
	coefficients []float64
}

type blockSample struct {
	input, timeNorm, scan, timeResidual, channelNorm, output []float64
}

const (
	blockLogSlots = 10
	blockWidth    = 1 << blockLogSlots
	blockHidden   = 4096
	blockBaby     = 32
)

type blockWeights struct {
	width, hidden         int
	time                  timeMixWeights
	timeGain, channelGain []float64
	wk, wr, wv            []float64
	q, r                  [][]float64
	norms                 [2]normPolynomial
}

type blockFixture struct {
	blockWeights
	sequences, steps int
	samples          []blockSample
	digest           string
}

func readBlockFixture(path string) (blockFixture, error) {
	return readBlock(path, "RCB1")
}

func readBlockWeights(path string) (blockWeights, error) {
	block, err := readBlock(path, "RCW1")
	return block.blockWeights, err
}

func readBlock(path, tag string) (blockFixture, error) {
	var f blockFixture
	file, err := os.Open(path)
	if err != nil {
		return f, err
	}
	defer file.Close()
	digest := sha256.New()
	reader := bufio.NewReader(io.TeeReader(file, digest))
	var header struct {
		Tag                             [4]byte
		Width, Hidden, Sequences, Steps uint32
	}
	read := func(value any) error { return binary.Read(reader, binary.LittleEndian, value) }
	if err := read(&header); err != nil {
		return f, err
	}
	if string(header.Tag[:]) != tag || header.Width != blockWidth || header.Hidden != blockHidden {
		return f, fmt.Errorf("invalid %s magic or dimensions", tag)
	}
	if tag == "RCW1" {
		if header.Sequences != 0 || header.Steps != 0 {
			return f, fmt.Errorf("RCW1 must contain only public model weights")
		}
	} else if header.Sequences < 1 || header.Sequences > 8 || header.Steps < 1 || header.Steps > 3 {
		return f, fmt.Errorf("invalid RCB1 sequence dimensions")
	}
	f.width, f.hidden, f.sequences, f.steps = int(header.Width), int(header.Hidden), int(header.Sequences), int(header.Steps)
	for i := range f.norms {
		var count uint32
		var interval [2]float64
		if err := read(&count); err != nil {
			return f, err
		}
		if err := read(&interval); err != nil {
			return f, err
		}
		if !(interval[0] > 0 && interval[1] > interval[0] && interval[1] < math.MaxFloat64) ||
			(count != 4 && count != 8 && count != 16 && count != 32) {
			return f, fmt.Errorf("invalid normalization polynomial %d", i)
		}
		f.norms[i] = normPolynomial{interval[0], interval[1], make([]float64, count)}
		if err := read(f.norms[i].coefficients); err != nil {
			return f, err
		}
	}
	readArrays := func(size int, targets ...*[]float64) error {
		for _, target := range targets {
			*target = make([]float64, size)
			if err := read(*target); err != nil {
				return err
			}
		}
		return nil
	}
	t := &f.time
	if err := readArrays(f.width*f.width, &t.win, &t.wout); err != nil {
		return f, err
	}
	if err := readArrays(f.width, &f.timeGain, &t.mix, &t.decay, &t.c, &t.direct, &t.p0, &t.p1, &t.p2); err != nil {
		return f, err
	}
	if err := readArrays(f.width*f.hidden, &f.wk, &f.wr, &f.wv); err != nil {
		return f, err
	}
	if err := readArrays(f.width, &f.channelGain); err != nil {
		return f, err
	}
	f.q, f.r = make([][]float64, 4), make([][]float64, 3)
	if err := readArrays(f.hidden, &f.q[0], &f.q[1], &f.q[2], &f.q[3], &f.r[0], &f.r[1], &f.r[2]); err != nil {
		return f, err
	}
	f.samples = make([]blockSample, f.sequences*f.steps)
	for i := range f.samples {
		s := &f.samples[i]
		if err := readArrays(f.width, &s.input, &s.timeNorm, &s.scan, &s.timeResidual, &s.channelNorm, &s.output); err != nil {
			return f, err
		}
	}
	if _, err := reader.ReadByte(); err != io.EOF {
		return f, fmt.Errorf("unexpected trailing block data or read failure: %v", err)
	}
	f.digest = fmt.Sprintf("%x", digest.Sum(nil))
	return f, nil
}
