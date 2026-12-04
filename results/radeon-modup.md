# Reuse the modulus-raise transform in CKKS refresh

Lattigo v6.2.0 transforms the same expanded sparse ciphertext polynomial for every RNS digit during modulus raising. At ring degree 65,536, the stock loop transforms that polynomial 27 times. The reuse path transforms it once. The combined-key path also sums the six public sparse-to-dense key digits during setup, so the evaluator multiplies one key sum by the transformed polynomial. Each key sum stays on the evaluator.

| Modulus-raise path | Median | Range | Median paired reduction against stock |
|---|---:|---:|---:|
| Stock | 3.155 s | 2.804–3.356 s | |
| Reuse the transform | 2.210 s | 2.030–2.274 s | 30.2% |
| Reuse the transform and combine the key digits | 2.116 s | 2.001–2.226 s | 32.2% |

The host ran three encrypted activations from trained block 4 with the factored Radeon profile. Each round reused the ciphertext and evaluation keys across all three paths. After one warm-up, the six timed rounds rotated through all six execution orders. Both candidates were faster than stock in all six timed rounds. All three returned identical ciphertext coefficients and metadata, covering 3,538,944 RNS words per comparison. Combining the key digits took 52.9 ms once, outside the timer. The timed phase ran on the CPU. A separate [complete-refresh check](#compare-complete-radeon-refreshes) measured the effect on the Radeon path. [Measured rounds](radeon-modup-trained.json)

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

## Compare complete Radeon refreshes

The combined-key path completed all six timed pairs faster on the RX 5700 XT. The median paired reduction was 5.07%. Both paths ran 34 GPU modulus-down conversions and 22 GPU key switches per refresh. The client checked 12,288 decrypted values, with a maximum absolute error of 3.14 × 10⁻⁶ against the fixture. All 11,010,048 ciphertext residues matched between arms. [Raw pairs and setup memory](radeon-modup-refresh.json)

| Modulus-raise path | Median complete refresh | Complete refresh range | Median CPU modulus raise |
|---|---:|---:|---:|
| Stock | 16.837 s | 16.288 to 16.909 s | 3.446 s |
| Reuse the transform and combine the key digits | 15.871 s | 15.310 to 16.128 s | 2.461 s |

The benchmark cycles through the same three encrypted activations from trained block 4. It alternates which path runs first after one warm-up pair. The timer includes transfers and work inside the refresh. Setup and client checks run outside the timer. The benchmark measures individual refreshes. Full-model timing with the combined key remains open.

Both timed arms used the same file-backed key storage. During setup, the evaluator writes 2.44 GiB of regenerated evaluation-key coefficients to a temporary file that Linux can reclaim from RAM. It unlinks the file before writing, flushes it, and protects the mapping from writes before refresh. The previous in-memory attempt reported 6,933 MiB of Go heap after setup and stopped after warm-up under host memory pressure. The file-backed attempt reported 4,476 MiB at the same stage. These are Go heap measurements, and the mapping uses the operating system's file cache. A separate degree-1,024 CPU check reproduced the in-memory expanded keys and the complete refreshed ciphertext byte for byte.

### Reproduce the complete refresh comparison

Prepare Lattigo with the code and stock control from [the modulus-raise benchmark](#reproduce-the-modulus-raise-benchmark). Prepare the factored evaluator, fused modulus-down code, and block-4 fixture from [the Radeon refresh test](radeon-resident-moddown-refresh.md#reproduce-the-refresh-test). Use a Linux filesystem with room for the temporary key file.

```bash
git -C "$lattigo" apply "$patches/lattigo-modup-timing.patch"
git -C "$evaluator" apply "$patches/radeon-modup-refresh-test.patch"

go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 \
	-modfile "$build/trained.mod" -run '^TestMappedBootstrapKeys$' .

env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=6GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_DFT_FIXTURE="$reference/pbd430a-block-04.bin" \
	RADEON_MODUP_REFRESH_REPORT="$PWD/radeon-modup-refresh.json" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 12m \
	-modfile "$build/trained.mod" -run '^TestRadeonCombinedModUpRefresh$' .
```

## Count refresh work in the full model prefill

The prefill summary checks every block and prompt position, and counts each block's preparation once. It can run as soon as the last prefill block finishes. If vocabulary projection has also finished, its time appears separately. The report contains timings and work counts without token IDs or ciphertext fingerprints.

```bash
python3 results/summarize-radeon-autonomous.py \
	--trace "$run/evaluator.log" --prefill-positions 2 > "$run/prefill-summary.json"
```

In the signed-bit run on the RX 5700 XT, the two-token prefill completed 48 block evaluations and 70 refreshes. Refreshes took 1,030.725 of the 1,875.929 seconds recorded inside block evaluation, or 55%. The 26 block positions that used one refresh spent a median of 14.799 seconds per position refreshing. The 22 positions that used two spent a median of 29.143 seconds. Dividing by each position's refresh count gives similar individual refresh times across the two groups. This single prefill observation leaves the first token's correctness, selector latency and follow-up decoding unmeasured. [Prefill timings](radeon-signed-prefill-phases.json)

## Fold a channel correction into the time readout

The shared-normalization circuit estimates the channel output from the normalized block input. A serial block computes the channel output from the normalized time residual. The screen fits the difference between those two channel outputs using features already computed by the time branch. A correction learned on the time output changes its readout from W to (I + Aᵀ)W. A correction learned directly on the gate features changes it to W + Aᵀ. The dimensions and encrypted operation count of the shared circuit stay the same.

The block-9 check used two trained reference sequences. It fit three variants on the first sequence and checked the fold against an explicit correction across all 6,144 output values per variant. The largest disagreement was 6.94 × 10⁻¹⁸. The second sequence gave nearly identical channel errors for the original shared fit and all three corrections. This check establishes the algebra. Next-token quality and encrypted precision require separate tests. [Fixture checks](radeon-ssm-time-readout-refit-fixture.json)

The [quality screen](screen_ssm_time_readout_refit.py) ranks the variants on separate training windows before it evaluates the selected variant and its affine-only control on validation text. It first reproduces the measured twelve-block control and uses the same next-token thresholds. Use the same checkpoint, maps and WikiText splits as the earlier shared normalization screen. [Quality inputs and reproduction](radeon-5700xt.md#test-single-block-extensions-of-the-twelve-block-layout)

## Screen lower-degree channel gates

The trained channel branch multiplies a cubic activation by a quadratic gate. This screen drops or refits the leading term of one factor at a time to produce a degree-four product. It also tests a ridge correction to the output projection, which can be folded into the existing readout weights.

The screen reproduces the trained channel output and uses separate three-position sequences for fitting and checking each block. It covers serial block 9 and shared-normalization block 20. Both missed the 3% held-out relative RMS error gate. The lowest errors were 14.27% at block 9 and 35.58% at block 20, both after refitting the readout. These are plaintext channel-output errors from a small fixture screen. [Per-fit errors and fixture digests](radeon-ssm-channel-degree.json)

Set `reference` to the reference fixture directory from the shared-normalization export. Use the binary fixtures and accompanying JSON reports.

```bash
env OPENBLAS_NUM_THREADS=1 python3 results/screen_ssm_channel_degree.py \
	"$reference/pbd430a-block-09.bin" "$reference/pbd430a-block-20.bin"
```

## Copy evaluation-key coefficients during refresh

The Radeon gadget product takes one decomposition digit and one evaluation-key coefficient per modular product. The host still reduces every digit below its modulus `q`. That keeps the product below `q × 2⁶⁴` for any 64-bit key coefficient. The existing Montgomery kernel returns a canonical residue using that bound, so the host can copy key rows directly into the upload buffer.

At ring degree 65,536, the RX 5700 XT returned identical ciphertexts in all six timed pairs. Each arm ran 22 GPU key switches, 34 GPU modulus-down conversions, and one combined modulus raise per refresh. GPU modulus-down had zero fallbacks. The largest decrypted error over the 1,024 checked values per refresh was 2.77 × 10⁻⁶.

Median packing time fell from 0.922 s to 0.694 s. Copying was faster in all six pairs. The ranges were 0.863–0.949 s for normalization and 0.682–0.707 s for copying. The packing counter includes digit packing and the host copy of the result. Full-refresh medians were 14.812 s and 14.031 s. The full-refresh ranges overlapped, and the candidate took longer in one pair. This leaves the full-refresh latency effect uncertain.

The comparison reused three encrypted trained activations and one key. It alternated which arm ran first and excluded one warm-up pair. Recent host I/O pressure was 43.52% at setup. The timer covers complete refreshes after key setup. Encrypted generation latency remains unmeasured with this change. [Timed rounds and scope](radeon-gadget-key-copy.json) · [Test patch](radeon-gadget-key-copy-test.patch)

Prepare the evaluator, patched Lattigo, and module file from the autonomous generation recipe. Keep the OpenCL setup and Radeon heartbeat from the complete-refresh comparison. Set `reference` to the directory containing the trained block-4 fixture. Apply the test patch and run the paired comparison. [Autonomous evaluator recipe](radeon-encrypted-vocab.md#check-full-model-autonomous-generation)

```bash
git -C "$evaluator" apply "$patches/radeon-gadget-key-copy-test.patch"

env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=6GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_DFT_FIXTURE="$reference/pbd430a-block-04.bin" \
	RADEON_GADGET_KEY_COPY_REPORT="$PWD/radeon-gadget-key-copy.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 -timeout 15m \
	-modfile "$run/evaluator.mod" -run '^TestRadeonDirectGadgetKeyCopy$' .
```

## Reuse gadget-product host buffers across modulus shapes

Each refresh context keeps a shared host buffer for the packed key, decomposition digits, and product readback. The OpenCL uploads and readbacks finish before the next gadget product can use that buffer. Each modulus shape keeps its own OpenCL allocations and decomposition workspace.

For the five factored DFT shapes at ring degree 65,536, the calculated capacity for the three host arrays falls from 1,142 MiB to 320 MiB per context. The calculation covers the arrays after all five shapes have run. The reduced-ring check exercised the same five shapes with a synchronous CPU transfer model. Three independent keys and both decomposition modes matched all 823,296 coefficient residues against Lattigo. Peak memory, swap, and latency on the Radeon remain unmeasured. [Buffer calculations and check results](radeon-gadget-shared-staging.json)

Apply the [shared staging patch](radeon-gadget-shared-staging.patch) after the [selector workspace patch](radeon-vocabulary-router.md#profile-each-selector-refresh). Run `TestRadeonGadgetStaging` with `RADEON_TEST_STAGING_GPU='RX 5700 XT'` and `RUSTICL_ENABLE=radeonsi` to use the device. To reproduce the CPU transfer check, copy the five source and module files from the patched evaluator into a temporary directory. Add the [CPU transfer model](radeon-gadget-staging-cpu-model.go).

```bash
scratch=$(mktemp -d)
cp "$evaluator/ckks"/{go.mod,go.sum,opencl_gadget.go,parallel_decomposition.go,opencl_gadget_staging_test.go} "$scratch/"
cp "$patches/radeon-gadget-staging-cpu-model.go" "$scratch/opencl_cpu_model.go"
CGO_ENABLED=0 RADEON_TEST_STAGING_GPU='CPU transfer model' \
	go -C "$scratch" test -p 1 -parallel 1 -count=3 -v -run '^TestRadeonGadgetStaging$' .
```

## Write decomposition digits directly into staging

Each modulus shape borrows coefficient rows from the shared upload buffer for its decomposition output. The two-worker path uses the product readback buffer for inverse NTT scratch before the GPU writes the product. The device receives the same layout, and the host normalizes digit rows in place. The shape releases its row references before the OpenCL call.

At ring degree 65,536, the calculated retained payload for keys, digits, products, and decomposition scratch falls from 710.5 MiB to 320 MiB per context after visiting the five factored DFT shapes. This saves another 390.5 MiB beyond the shared transfer buffer. The calculation excludes GPU buffers and other evaluator allocations.

The reduced-ring check alternated six modulus shapes, including two auxiliary modulus counts. Three fresh-key runs matched all 909,312 residues against Lattigo across both decomposition modes. The test filled the existing staging buffer with noncanonical values before each reuse. Peak memory and latency on the Radeon remain unmeasured. [Buffer model and correctness checks](radeon-gadget-direct-decomposition.json)

Apply the [direct-decomposition patch](radeon-gadget-direct-decomposition.patch) after the shared staging patch. Use the same `TestRadeonGadgetStaging` command to repeat the CPU transfer or device check.

## Share the gadget workspace between the model and selector

The sparse model refresh and the wide token selector run in sequence. Both now borrow the same OpenCL gadget buffers and host staging. Each keeps its own CKKS evaluator, modulus-down state, and work counters. The session closes the shared workspace when evaluation ends.

The degree-65,536 factored profiles passed the RLWE parameter compatibility check. When both paths visit all five factored DFT shapes, the calculated peak host staging capacity falls from 640 MiB to 320 MiB. The requested OpenCL coefficient buffers fall from 2,284 MiB to 1,142 MiB. These counts cover the gadget payload. Device residency, peak process memory, and runtime still need a Radeon run.

The reduced-ring check alternated two independently keyed evaluators across six shared shapes. Three fresh key pairs and both decomposition modes matched all 1,818,624 residues against Lattigo. Switching evaluators preserved the same shape objects and kept each evaluator's product counts separate. A mismatched modulus chain was rejected. [Parameter and transfer checks](radeon-gadget-session-workspace.json)

Apply the [session workspace patch](radeon-gadget-session-workspace.patch) after the direct-decomposition patch. Use `TestSelectorRefreshWorkspaceProfile` for the parameter check and `TestRadeonGadgetStaging` for the transfer check.

## Reuse the OpenCL allocation across modulus shapes

The shared workspace uses one OpenCL context and kernel. Each coefficient buffer grows when a modulus shape needs more space. The upload and readback use the active dimensions. If a buffer or kernel argument update fails, the evaluator discards the context before it can dispatch another product.

For the five degree-65,536 shapes, the calculated retained coefficient capacity falls from 1,142 MiB with one allocation per shape to 320 MiB with one resizable allocation. The calculation excludes temporary overlap during growth and driver memory. Radeon residency and token latency remain unmeasured. [Buffer calculations and check results](radeon-gadget-device-capacity.json)

The reduced-ring check matched 1,990,656 residues against Lattigo across three independent key pairs and two decomposition modes. A separate C check used a mock OpenCL driver to verify the transfer lengths after shape changes and confirm buffer cleanup after failed binds. The hardware check is pending.

Apply the [device-capacity patch](radeon-gadget-device-capacity.patch) after the session workspace patch. Repeat `TestRadeonGadgetStaging` on the Radeon or use the updated [CPU transfer model](radeon-gadget-device-capacity-cpu-model.go) with the reduced-ring procedure above. To run the C check, compile the patched `opencl.c` through the mock driver test. [C mock driver check](check-radeon-gadget-device-capacity.c)

```bash
cc -std=c99 -O1 -ffunction-sections -fdata-sections -Wl,--gc-sections \
	-I "$evaluator/ckks/include" -I "$evaluator/ckks" \
	"$patches/check-radeon-gadget-device-capacity.c" -o "$scratch/check-opencl-capacity"
"$scratch/check-opencl-capacity"
```

## Expand seeded rotation keys on demand

The evaluator can map the coefficients received from the client and regenerate the uniform coefficients from the existing key seed. The sparse model and wide selector share a single cache of expanded rotation keys. The cache keeps the most recently used rotations within its byte budget. The evaluator expands the relinearization key once during setup.

At ring degree 1,024, the mapped key file shrank from 47,251,456 bytes to 23,625,728 bytes. All six refresh ciphertexts matched the eager control exactly. The runs reused one seeded key set and one encrypted activation. The cache that held one rotation had zero hits. The cache that held all 18 rotations had 46 hits across two refreshes. Both existing eager mapping modes still returned identical expanded keys and refresh ciphertexts. [Reduced-ring checks and cache counts](radeon-lazy-seeded-refresh.json)

Apply the [Lattigo key-provider patch](lattigo-refresh-key-provider.patch) after the existing modulus-up patches. Apply the [lazy refresh patch](radeon-lazy-seeded-refresh.patch) after the device-capacity patch above. Run `TestLazySeededRefresh` and `TestMappedBootstrapKeys` for the CPU checks.

For a seeded evaluation session, set `RADEON_BOOTSTRAP_KEY_DIR` and `RADEON_LAZY_REFRESH_CACHE_MIB=512` on the evaluator to try on-demand expansion. Set the cache budget to zero to regenerate rotation keys without retaining them. Run `TestRadeonLazySeededRefresh` with `RADEON_LAZY_REFRESH_REPORT` and the Radeon fixture and driver settings from the refresh comparison above.

The RX 5700 XT test reached its 18-minute limit after a warm-up and two alternating timed pairs. All three pairs matched the output ciphertext residues. Each arm completed 22 GPU key-switch products and 34 GPU modulus-down conversions per refresh. With keys expanded before timing, the two refreshes took 96.35 and 81.65 seconds. The 512 MiB on-demand cache took 174.99 and 182.64 seconds and regenerated 47 rotation keys in each refresh with zero cache hits. These timings cover two individual refresh pairs. Full-session latency with pinned rotations remains to be measured. [Checked pairs and timeout](radeon-lazy-seeded-refresh.json)

Over a 138.27-second window late in that run, Linux accounted 141.98 seconds of CPU time to the test process and the AMD DRM client reported 0.21 seconds of compute-engine activity. The window covers the end of round 2's on-demand arm, its checks, and the start of round 3's on-demand arm. The first three pairs used 814 seconds of measured evaluation time before setup and checks. At that pace, the 18-minute limit could only cover part of the planned benchmark. [Sample totals](radeon-lazy-seeded-refresh.json) · [Linux DRM usage counters](https://github.com/torvalds/linux/blob/master/Documentation/gpu/drm-usage-stats.rst)

### Keep frequently reused rotations in the cache

Each refresh requests a repeatable sequence of Galois keys. A cache that evicts the least recently used key can evict a rotation before the next refresh needs it again. The replay uses the factored transform order and the request counts from two completed Radeon selector phases. At 512 MiB, the replay found zero hits with least-recently-used eviction. Retaining offsets `1,2,3,4,1024` fit within the same budget and reduced modeled regeneration. The recorded Lattigo lookup order matched the model at degree 1,024 for both sparse and full-width inputs. [Replay outcomes and reference checks](radeon-pinned-refresh-keys.json)

A separate degree-512 control ran two real refreshes in each arm. The two arms started with the same seeded keys and encrypted activation. Both outputs matched the eager ciphertext coefficients and metadata exactly. Pinning one rotation produced three hits at the one-key budget. The full-ring cache behavior and device latency still need measurement.

Apply the pinned-rotation patch after the on-demand key patches. For the degree-65,536 experiment, set `RADEON_LAZY_REFRESH_PIN_ROTATIONS=1,2,3,4,1024` with `RADEON_LAZY_REFRESH_CACHE_MIB=512` in the evaluator environment. The evaluator checks the list and budget against the enrolled key set before evaluation. The optional offset `-1` refers to conjugation.

```bash
git -C "$evaluator" apply "$patches/radeon-pinned-refresh-keys.patch"
cp "$patches/check-radeon-refresh-key-access.go" "$evaluator/ckks/refresh_access_test.go"
go -C "$evaluator/ckks" test -p 1 -v -count=1 -modfile "$modfile" \
	-run '^(TestFactoredRefreshAccessOrder|TestPinnedSeededRefresh)$' . > "$run/key-access.log"
python3 "$patches/plan-radeon-refresh-key-cache.py" --reference "$run/key-access.log"
```

### Receive on-demand refresh keys directly into the mapping

The streamed evaluator reads the seeded refresh coefficients from the pipe into their file-backed rows. The rotation cache generates the companion rows as needed. The residual keys are expanded in their mapping during receipt. The client uses the existing seeded wire format.

A degree-256 CPU test measured total Go allocations during key receipt and mapping. In six alternating pairs the medians were 2.62 MB for decode-then-map and 0.42 MB for direct mapping. The measurement excludes mapped pages and does not give peak memory. Both paths preserved the seeded wire bytes and mapped the same 2,170,880 coefficient bytes. The paired CKKS refresh matched every ciphertext coefficient and its metadata. [Allocation pairs and correctness checks](radeon-streamed-lazy-refresh.json)

Apply the [streamed on-demand patch](radeon-streamed-lazy-refresh.patch) after the pinned-rotation patch and run `TestStreamedLazyRefreshWire` and `TestStreamMappedKeyWire`. Set `RADEON_STREAM_MAPPED_KEYS=1` with `RADEON_MAPPED_KEY_COMPONENTS=all` in the evaluator environment. With `RADEON_LAZY_REFRESH_CACHE_MIB=512`, the refresh map holds the received component. Pass `--stream-mapped-keys --lazy-refresh-cache-mib 512 --pin-refresh-rotations 1,2,3,4,1024` to the [profiled generation runner](radeon-signed-bit-live-stages.md#verify-and-profile-two-streamed-replies-on-the-radeon) to verify the combined mode. Pass the same options to `--verify-progress`. The combined Radeon run passed isolated enrollment and recorded timings for the first block at both prompt positions. [Partial prefill profile](radeon-signed-bit-live-stages.md#sample-the-evaluator-during-encrypted-prefill)

### Map rotation keys as the evaluator first uses them

The prototype writes each generated rotation key directly into a temporary file mapping on first use. Later refreshes share the mapped rows, and Linux can reclaim the file-backed pages under memory pressure. The client sends the same seeded wire bytes.

A degree-512 CPU test used three distinct encrypted inputs under the same key set. The cache expanded 15 rotation keys during the first refresh and reused them for both later refreshes. The test flushed the generated rows and requested page discard after the first refresh. All three output ciphertexts matched the eager control exactly, and the client checked all 96 decoded values. The test verified that every generated rotation row lay inside the 10,420,224-byte mapping. Device timing and peak resident memory remain to be measured. [File-backed cache checks](radeon-lazy-seeded-refresh.json)

Apply the [file-backed rotation cache patch](radeon-mapped-refresh-rotations.patch) after the streamed on-demand patch. Run `TestMappedSeededRefreshCache` with the same Lattigo patch stack and Go test command used for the pinned-rotation tests.

## Read ahead one evaluation key during decomposition

At the start of the final selector in a live RX 5700 XT run, the evaluator recorded 7.24 GB of storage reads and 913,516 major faults over 128.8 seconds. A separate 63.4-second window during later model blocks recorded 0.25 GB of reads and 3,101 major faults. The counters aggregate all evaluator reads, and host swap activity overlapped the selector window. The two samples cover different work. They leave the source of the earlier slow blocks unresolved. [Runtime counters](radeon-mapped-selector-read-ahead.json)

The experiment requests Linux read-ahead for one contiguous mapped gadget key before decomposing the ciphertext. It checks that both key components occupy the mapped range at the requested level. An isolated degree-1,024 check brought all 40 pages of a 163,840-byte test key into memory and verified its unchanged bytes. It skipped a heap key and a key at a different level. [Read-ahead test patch](radeon-mapped-selector-read-ahead.patch)

Read-ahead did not establish a Radeon speedup. Median refresh times were 28.27 s for the control and 28.18 s with read-ahead in five timed pairs. The ranges overlapped. Both arms read about 7.25 GB per refresh and produced identical ciphertexts within each pair. The arms alternated after one warm-up pair and reused the same encrypted scores. The host showed 52% I/O pressure before the run. [Device timings and work counts](radeon-mapped-selector-read-ahead.json)

Apply the patch after the [cold-key cache test](radeon-encrypted-vocab.md#measure-the-cost-of-cold-refresh-keys). Run `TestMappedGadgetReadAheadPages` with `RADEON_READ_AHEAD_TEST_DIR` set to a directory on the storage being tested. Run `TestRadeonMappedSelectorReadAhead` with the same score fixture and parameters as the cold-key benchmark. Both timed arms request eviction and record starting page residency, storage reads, and full refresh time. They verify identical ciphertexts and work counts.

## Use the combined key in a split session

The RX 5700 XT ran trained checkpoint blocks 4 and 5 through two encrypted replies. The client matched all 2,048 hidden values against its reference, with a largest reported absolute error of 1.99 × 10⁻⁶. The evaluator used the combined key in all four refreshes. It completed all 88 GPU key-switch products and all 136 GPU modulus-down conversions, with zero fallbacks. It retained the same file-backed mapping for both replies. This run measures correctness across separate requests. [Split-session measurements](radeon-modup-session.json)

Prepare the evaluator and patched Lattigo from [the complete refresh comparison](#reproduce-the-complete-refresh-comparison). Apply the [generation modulus-down patch](radeon-moddown-generation.patch) before the session patch.

```bash
git -C "$lattigo" apply "$patches/lattigo-modup-session-counter.patch"
git -C "$evaluator" apply "$patches/radeon-modup-session.patch"
go -C "$evaluator/ckks" build -p 2 -modfile "$build/trained.mod" -o radeon-ckks .
```

Set `RADEON_MODUP_MODE=combined` and `RADEON_BOOTSTRAP_KEY_DIR` to a private writable directory on a Linux filesystem. Use the existing packed seeded session with the factored profile and fused GPU modulus-down. The evaluator logs one combined key switch per refresh. It unlinks the backing file before writing coefficients and releases the mapping when the session closes. [Generation and verification command](radeon-resident-moddown-refresh.md#verify-gpu-modulus-conversion-through-state-renewal)

Add `--combined-modup` to the full-generation verifier to check the combined switch count against the verified refresh schedule. Set `adapted` to the wider-normalization export used for generation.

```bash
python3 "$patches/verify-full-radeon.py" --exact-time --packed-channel \
	--parallel-plan "$adapted/generation-oracle.json" \
	--factored-bootstrap --gpu-moddown fused --combined-modup adapted-tokens.jsonl adapted-evaluator.log
```

### Map the residual evaluation-key coefficients

A separate run repeated the two-block split check with both evaluation-key mappings and a 12 GiB Go memory target. The residual mapping held 1.60 GiB and the refresh mapping held 2.44 GiB. The evaluator's Go heap measured 6.07 GiB after setup. Linux accounts for the mapped pages outside the Go heap. The client matched all 2,048 hidden values. All four refreshes used the combined key and all 136 GPU modulus-down conversions finished without fallback. [Split-session measurements](radeon-modup-session.json)

Apply the residual-key mapping patch on top of the combined split evaluator and rebuild. Set `RADEON_RESIDUAL_KEY_DIR` to the same private writable directory as `RADEON_BOOTSTRAP_KEY_DIR`. The two mappings belong to the evaluator session. The client uses the existing seeded wire format.

```bash
git -C "$evaluator" apply "$patches/radeon-residual-key-mapping.patch"
go -C "$evaluator/ckks" build -p 2 -modfile "$build/trained.mod" -o radeon-ckks .
```

### Map both components of the expanded keys

The evaluator can copy the received component into the same file-backed mapping as the component it regenerates. A degree-1,024 CPU check reproduced the original expansion and refreshed ciphertext byte for byte with either mapping mode.

On the RX 5700 XT, the same binary ran blocks 4 and 5 across two encrypted replies in each mode with an 8 GiB Go memory target. Each session matched 2,048 decrypted values and completed 136 GPU modulus-down conversions without fallback. The largest absolute error across both sessions was 2.00 × 10⁻⁶. [Memory samples and correctness checks](radeon-mapped-key-components.json)

| Evaluator memory | Regenerated component mapped | Both components mapped |
|---|---:|---:|
| Go heap after setup | 6.07 GiB | 2.03 GiB |
| Anonymous RSS after the first reply | 8.47 GiB | 8.06 GiB |
| Anonymous RSS after the second reply | 8.44 GiB | 7.79 GiB |
| File-backed RSS after the second reply | 3.29 GiB | 6.51 GiB |
| Total RSS after the second reply | 11.73 GiB | 14.30 GiB |

The client sampled the Linux process after each reply. These samples cover one session per mode and exclude peak memory between replies. Both components use 8.09 GiB of temporary file capacity across the residual and refresh keys. The evaluator maps those files read-only before computing the replies.

Apply the [both-components patch](radeon-mapped-key-components.patch) after the residual-key mapping patch. Use the same combined split fixtures, key directories, OpenCL setup, and heartbeat. Set `RADEON_TEST_REPORT_MEMORY=1` for the local split test. Build one test binary and use it in both runs. The empty setting maps the regenerated component.

```bash
go -C "$evaluator/ckks" test -c -p 2 -modfile "$build/trained.mod" -o "$build/evaluator.test" .
"$build/evaluator.test" -test.v -test.run '^TestMappedBootstrapKeys$'
for components in '' all; do
	env GOMEMLIMIT=8GiB RADEON_TEST_REPORT_MEMORY=1 RADEON_MAPPED_KEY_COMPONENTS="$components" \
		"$build/evaluator.test" -test.v -test.run '^TestSplitSessionCarriesState$'
done
```

### Check the live parameter profile

The evaluator with both key mappings reproduced the exact degree-65,536 prime lists for the stock and factored layouts. The combined modulus-raise run used the factored layout. [Parameter records](radeon-factored-moduli.json)

```bash
RADEON_TEST_FACTORED_BOOTSTRAP=1 ckks/radeon-ckks -parameters > factored-parameters.json
```

The pinned rotated-primal-meet model reproduced its published boundary estimate at `log₂(QP) = 1436` and estimated 130.49 attack-cost bits at the evaluator's exact bootstrap modulus. The run used ring degree 65,536, a sparse ternary secret of weight 192, and error standard deviation 3.2. The result covers this one attack model and this one key exposure. [Numerical run](radeon-factored-attack-estimate.json) · [Published parameter table](https://github.com/jdumezy/rlwe-params/blob/2eb0e137e2874b03167956eeeb32d34632be41fe/tables/128bits_security.md) · [Estimator implementation](https://github.com/jdumezy/rlwe-params/blob/2eb0e137e2874b03167956eeeb32d34632be41fe/rlwe_params/adapters/_exact.py)

The client creates the key targeting the encapsulation secret with the first ciphertext prime and first auxiliary prime. It creates the reverse key under the main secret with the full bootstrap moduli. The evaluator combines the received reverse-key digits locally. The modulus checks cover these modeled key exposures. Private-prompt use also depends on the client response protocol and how it handles evaluator-supplied ciphertexts. [Lattigo key generation](https://github.com/tuneinsight/lattigo/blob/v6.2.0/circuits/ckks/bootstrapping/keys.go) · [Lattigo security model](https://github.com/tuneinsight/lattigo/blob/v6.2.0/SECURITY.md)

## Screen the modular reduction depth

Each refresh uses a degree-30 cosine approximation and three double-angle steps for modular reduction. A plaintext replay kept the factored profile's first modulus, integer range, and message ratio. It sampled 257 fractional offsets between −1/256 and 1/256 at each of the 31 integer positions. The default had a maximum fractional residue error of about 5.81 × 10⁻⁶. Every tested shallower setting lost that precision. The replay confirmed each setting's worst observed error at 256-bit precision. [Scalar results](radeon-mod1-depth-screen.json)

Run the screen from the repository root with the pinned Lattigo version in `ckks/go.mod`.

```bash
go -C ckks run ../results/screen-radeon-mod1.go
```

For projection work at a smaller ring degree, see the [packed-channel benchmark](radeon-packed-channel-ring.md).

## Share modulus conversion across projection rotations

The evaluator can accumulate rotated giant-step outputs in the extended RNS basis. It converts the sum back to the ciphertext basis once per component. The Radeon still computes the projection groups. The host performs the rotations and the final two conversions.

The RX 5700 XT ran trained blocks 4 and 5 across two encrypted replies in each mode. The client matched 2,048 hidden values per mode. The largest reported error across the sessions was 2.42 × 10⁻⁶. Both runs completed 256 OpenCL projection groups and 136 GPU modulus conversions inside refresh without fallback. [Counts and timings](radeon-shared-projection-moddown.json)

| Projection rotation path | Host projection conversions | Sum of evaluator phases excluding preparation and refresh |
|---|---:|---:|
| Convert each rotated group | 992 | 87.20 s |
| Convert the sum of rotated groups | 32 | 72.62 s |

The test ran the stock mode first and the shared mode second. Each mode ran once. Full-model latency and timing repeatability remain open.

Apply the [shared projection conversion patch](radeon-shared-projection-moddown.patch) after the [residual-key mapping patch](radeon-residual-key-mapping.patch). Reuse the two-block fixtures and the packed, compact time-mix configuration from the split-session check above. Use one test binary and run `TestSplitSessionCarriesState` with `RADEON_PROJECTION_MODDOWN=stock` and then with `RADEON_PROJECTION_MODDOWN=shared`.

## Reuse encoded projection weights

The evaluator can save encoded diagonals for public model weights and map them read-only on a later request. The archive identifies the weights, CKKS parameters, and projection layout by digest. The evaluator verifies the encoded coefficients before using them and releases the mapping when the block finishes.

The RX 5700 XT ran trained blocks 5 and 6 twice, once with the archive disabled and once with the archive enabled. Both sessions replayed two activations from the same reference fixtures and used an 8 GiB Go memory target. Each session matched all 2,048 decrypted values and completed all 136 GPU modulus-down conversions without fallback. [Measured preparation and checks](radeon-projection-cache.json)

| Weight preparation across both blocks | Archive off | Archive on |
|---|---:|---:|
| First reply | 8.62 s | 11.17 s |
| Follow-up reply | 22.63 s | 1.37 s |

The archive run wrote eight files totaling 1.68 GB for the first reply. It reused all eight on the follow-up. The table measures preparation, including archive I/O, from one run per configuration. Full-model latency with the archive remains to be measured.

Apply the [projection archive patch](radeon-projection-cache.patch) after the [residual-key mapping patch](radeon-residual-key-mapping.patch). Repeat the combined split test with the block 5 and 6 fixtures from the 12-block export. Renumber their normalization fit records from zero. Set `RADEON_PROJECTION_CACHE_DIR` to an empty evaluator-owned directory for the archive run.

### Test a compact projection archive

The [prototype](radeon-compact-projection-coefficients-test.patch) stores signed coefficients before converting them to RNS and applying the NTT. It reconstructs the evaluator's Montgomery coefficients on read. Each group uses four bytes per coefficient where possible and eight bytes where needed. A CPU check matched every residue from the existing encoder in synthetic tests of both widths.

The CPU test sampled three groups from each of the four projections in trained block 15. All samples fit four bytes per coefficient. The combined payload fell from 75 MiB to 7.5 MiB, and restoration reproduced all 9,830,400 reference residues across the sampled groups. In-memory restoration finished sooner in all 72 timed pairs. Median paired reductions ranged from 43.3% to 60.2% by projection. [Trained projection measurements](radeon-compact-projection-coefficients.json)

Apply the test patch to the [autonomous evaluator](radeon-encrypted-vocab.md#check-full-model-autonomous-generation). Run `TestCompactProjectionCoefficientRoundTrip` for the synthetic check. Set `RADEON_COMPACT_PROJECTION_MODEL` to a public trained block file and run `TestCompactProjectionCoefficients` for the sampled projection comparison. The timer compares in-memory reconstruction with encoding from resident floating-point weights.

### Enable compact archives in the evaluator

Apply the [compact archive evaluator patch](radeon-compact-projection-cache.patch) to the [signed-bit evaluator build](radeon-signed-bit-live-stages.md). Set `RADEON_COMPACT_PROJECTION_CACHE_DIR` on the evaluator to enable archives for compact time mixing and packed channels. The cache key identifies the public model block, projection, and CKKS parameters. The evaluator checks the archive checksum before use. It rebuilds a damaged archive from the public model and publishes the replacement atomically.

The evaluator restores one diagonal group into the existing buffer at a time. Run `TestCompactProjectionArchiveRoundTrip` to check both coefficient widths, warm reuse, and recovery after truncation. For an encrypted two-block comparison, run `TestSplitSessionCarriesState` twice on trained blocks 15 and 16 from the packed lookahead pilot. Use the same input fixtures and evaluator build for both runs. Enable the compact archive for the second session with an empty archive directory. Its first frame should write four archives per block, and its second frame should reuse all four. The archive round-trip passed on CPU. The RX 5700 XT comparison is queued.

### Use compact archives with the smaller channel ring

The evaluator uses the selected ring parameters when it opens or creates a channel archive. The time-mix archives remain shared because that branch uses the model ring in both configurations. Three CPU trials of a synthetic block passed at both ring degrees. Switching to the smaller channel ring reused two time-mix archives and wrote two separate channel archives. Warm runs restored every coefficient exactly. The signed-bit enrollment test passed in the same build. [Combined build checks](radeon-mixed-ring-projection-cache.json)

Start from the [signed-bit evaluator build](radeon-signed-bit-live-stages.md). Apply the three patches in order.

```bash
git -C "$evaluator" apply "$patches/radeon-signed-bit-small-channel.patch"
git -C "$evaluator" apply --exclude=ckks/block.go "$patches/radeon-compact-projection-cache.patch"
git -C "$evaluator" apply "$patches/radeon-mixed-ring-projection-cache.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v -modfile "$modfile" \
	-run '^(TestCompactArchiveWithSmallerRing|TestSignedBitSmallChannelEnrollmentAcrossProcesses)$' .
```

Set `RADEON_COMPACT_PROJECTION_CACHE_DIR` on the evaluator and use `-block-log-n 16 -autonomous -small-channel-ring -signed-bit-reply` on the client for the combined configuration. Full-model Radeon latency for this build remains unmeasured.

## Defer Montgomery reduction in the projection kernel

The candidate accumulates products in a 128-bit integer and applies Montgomery reduction once to the sum. The fast path requires canonical residues, at most 64 products, and a modulus below 2⁵⁸. The control reduces each product before adding it. The candidate uses the control loop outside its bounds.

The RX 5700 XT produced identical residues for the two kernels at the packed-channel and bootstrap-gadget buffer shapes. Each shape reused the same random canonical residues across all rounds. A separate comparison used six encrypted activations from trained block 15 at ring degree 65,536. Both arms used the same encrypted input, encoded weights, and keys in each pair. The arms alternated which ran first and each ran 64 device groups per activation. The six returned ciphertext pairs matched coefficient for coefficient, including their metadata. All final channel values passed the plaintext reference check. [Kernel and trained-channel measurements](radeon-delayed-montgomery.json)

The trained channel timing is inconclusive. The candidate completed four of six pairs sooner. The median wall times were 5.34 s for the control and 5.42 s for the candidate, with overlapping ranges. Applying the isolated packed-channel probe's median group difference to all 64 groups would account for about 0.086 s per activation. The trained paired differences varied by more than that. The production kernel uses per-product reduction.

Prepare the source from the [autonomous evaluator recipe](radeon-encrypted-vocab.md#check-full-model-autonomous-generation). Export the [full affine adaptation](radeon-5700xt.md#measure-the-full-12-block-adaptation), set `reference` to its reference directory, and use the same OpenCL environment and Radeon heartbeat. Apply the experiment patch in the prepared evaluator tree.

```bash
git -C "$evaluator" apply "$patches/radeon-delayed-montgomery-test.patch"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=11GiB \
	RADEON_TEST_GPU='RX 5700 XT' PACKING_FIXTURE="$reference/pbd430a-block-15.bin" \
	RADEON_MONTGOMERY_DOT_CL="$evaluator/ckks/project_delayed_montgomery.cl" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 10m \
	-modfile "$modfile" -run '^TestRadeonDelayedMontgomeryTrainedChannel$' .
```

To repeat the random-residue probe, create `primes.json` from the exact modulus lists in the measured report. Set `RADEON_MONTGOMERY_DOT_CL` to the same candidate kernel path.

```bash
run=$(mktemp -d)
python3 - "$patches/radeon-delayed-montgomery.json" > "$run/primes.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    report = json.load(file)
projection, gadget = report["kernel_probe"]["shapes"]
print(json.dumps({
    "residual": [str(q) for q in projection["moduli"]],
    "bootstrap": [str(q) for q in gadget["moduli"]],
}))
PY
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=2GiB \
	RADEON_MONTGOMERY_DOT_CL="$evaluator/ckks/project_delayed_montgomery.cl" \
	RADEON_MONTGOMERY_DOT_PRIMES="$run/primes.json" RADEON_MONTGOMERY_DOT_REPORT="$run/dot.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 -timeout 4m \
	-modfile "$modfile" -run '^TestRadeonDelayedMontgomeryDot$' .
```
