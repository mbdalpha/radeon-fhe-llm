# Reuse the modulus-raise transform in CKKS refresh

Lattigo v6.2.0 transforms the same expanded sparse ciphertext polynomial for every RNS digit during modulus raising. At ring degree 65,536, the stock loop transforms that polynomial 27 times. The reuse path transforms it once. The combined-key path also sums the six public sparse-to-dense key digits during setup, so the evaluator multiplies one key sum by the transformed polynomial. Each key sum stays on the evaluator.

| Modulus-raise path | Median | Range | Median paired reduction against stock |
|---|---:|---:|---:|
| Stock | 3.155 s | 2.804–3.356 s | |
| Reuse the transform | 2.210 s | 2.030–2.274 s | 30.2% |
| Reuse the transform and combine the key digits | 2.116 s | 2.001–2.226 s | 32.2% |

The host ran three encrypted activations from trained block 4 with the factored Radeon profile. Each round reused the ciphertext and evaluation keys across all three paths. After one warm-up, the six timed rounds rotated through all six execution orders. Both candidates were faster than stock in all six timed rounds. All three returned identical ciphertext coefficients and metadata, covering 3,538,944 RNS words per comparison. Combining the key digits took 52.9 ms once, outside the timer. The timed phase ran on the CPU. Complete refresh and decode timings require separate measurements. [Measured rounds](radeon-modup-trained.json)

## Reproduce the modulus-raise benchmark

Prepare the full factored Radeon source and the trained block-4 fixture from the same public checkpoint. Use the existing OpenCL build environment. Set `patches`, `evaluator`, and `reference` to the absolute paths of the results folder, the prepared checkout, and the fixture folder. [Factored setup](radeon-resident-moddown-refresh.md#reproduce-the-refresh-test)

Create a writable copy of Lattigo v6.2.0 and save the stock `ModUp` method for the control arm.

```bash
lattigo=$(mktemp -d)
module=$(go mod download -json github.com/tuneinsight/lattigo/v6@v6.2.0 | jq -er .Dir)
cp -R "$module/." "$lattigo/"
chmod -R u+w "$lattigo"
python3 - "$lattigo" <<'PY'
from pathlib import Path
import sys

folder = Path(sys.argv[1]) / 'circuits/ckks/bootstrapping'
source = (folder / 'evaluator.go').read_text()
start = source.index('func (eval Evaluator) ModUp(')
stop = source.index('// CoeffsToSlots applies', start)
control = source[start:stop].replace(' ModUp(', ' ModUpControl(', 1)
(folder / 'modup_control.go').write_text(
    'package bootstrapping\n\nimport (\n\t"math"\n\n'
    '\t"github.com/tuneinsight/lattigo/v6/core/rlwe"\n'
    '\t"github.com/tuneinsight/lattigo/v6/ring"\n)\n\n' + control
)
PY
gofmt -w "$lattigo/circuits/ckks/bootstrapping/modup_control.go"
git -C "$lattigo" init -q
git -C "$lattigo" apply "$patches/lattigo-modup-reuse.patch"
git -C "$evaluator" apply "$patches/radeon-modup-trained-test.patch"
```

Point a temporary Go module file at the patched library and run the test.

```bash
build=$(mktemp -d)
cp "$evaluator/ckks/go.mod" "$build/trained.mod"
cp "$evaluator/ckks/go.sum" "$build/trained.sum"
go mod edit -replace "github.com/tuneinsight/lattigo/v6=$lattigo" "$build/trained.mod"
env GOMAXPROCS=2 GOMEMLIMIT=15GiB RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_DFT_FIXTURE="$reference/pbd430a-block-04.bin" \
	RADEON_MODUP_REPORT="$PWD/radeon-modup-trained.json" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 6m \
	-modfile "$build/trained.mod" -run '^TestTrainedModUpReuse$' .
```
