# Balance longer CKKS scan windows

The recurrent scan uses a trained decay per channel. A longer window reduces how often the evaluator refreshes a saved scan checkpoint. Folding the decay into the input projection makes some projection and readout factors larger. A per-channel power of two balances the two factors without changing the linear recurrence.

The 24-block export has 24,576 scan channels. At 32 positions per window, the largest projection or readout factor fell from 26.88 to 1.94. At 64 positions, it fell from 41.37 to 8.31. [Coefficient bounds and ciphertext checks](radeon-scan-balancing-cpu.json)

## Check ciphertext accuracy at renewal

The CPU test ran with CKKS ring degree 1,024. It reused recorded trained projections with bounded amplitude variation over 68 positions and checked each arm against the plaintext recurrence. One cohort sampled blocks 15, 16, and 17 by decay. A second cohort included the channels in blocks 1, 18, and 20 that set the coefficient bounds. Each cohort used two independent keys.

On the extreme channels, refreshing the balanced checkpoint directly raised the 32-position readout error to 7.85 × 10⁻⁴. Saving the checkpoint in its original units kept the worst error below 1.64 × 10⁻⁷. The corresponding 64-position errors were 1.58 × 10⁻³ and 1.33 × 10⁻⁷. The candidate kept two renewals for the 32-position window and one for the 64-position window. After refresh, it used one plaintext multiplication and rescale to restore the balanced accumulator.

## Check a trained time branch on the Radeon

The RX 5700 XT evaluated both scan layouts at ring degree 65,536 on the trained time branch of block 20, using zero-based block numbering. Each layout processed the same encrypted inputs and evaluation keys. The first three positions use recorded checkpoint activations. Later positions repeat those activations with bounded amplitude variation. [Raw measurements](radeon-scaled-scan-full-ring.json)

| Scan window | Time branch | State refresh time | Per-position encoding time | State refreshes |
|---:|---:|---:|---:|---:|
| 4 positions | 302.04 s | 114.93 s | 0 s | 8 |
| 32 positions | 212.26 s | 13.65 s | 14.82 s | 1 |

Each layout ran once in the same process, with the four-position control first. The times cover 34 positions per layout and exclude initial projection setup, key setup, and client checks. The time branch includes the cost of encoding a new input projection at each position of the 32-position layout.

The client checked 34,816 branch values per layout against the plaintext recurrence. The largest branch error was 4.10 × 10⁻⁸. The 32-position layout saved its checkpoint at position 32, with a maximum checkpoint error of 6.77 × 10⁻⁸. Positions 33 and 34 matched after renewal. Every refresh used the combined modulus raise. All 306 modulus-down conversions finished on the Radeon. These timings cover one branch of one trained block.

### Reproduce the Radeon comparison

Prepare the evaluator with factored refresh, fused GPU modulus-down, combined modulus raising, and file-backed expansion of the residual and refresh keys. Set `evaluator`, `patches`, and `build` as in the combined refresh recipe. Set `reference` to the reference fixture directory from the 12-block shared-normalization export. Start the Radeon heartbeat as described in the refresh setup. [Combined refresh setup](radeon-modup.md#use-the-combined-key-in-a-split-session) · [Export](radeon-5700xt.md#measure-the-full-12-block-adaptation) · [Radeon setup](radeon-resident-moddown-refresh.md#reproduce-the-refresh-test)

```bash
git -C "$evaluator" apply "$patches/radeon-scaled-scan.patch"
key_dir=$(mktemp -d)
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=8GiB \
	RADEON_TEST_FACTORED_BOOTSTRAP=1 RADEON_TEST_GPU='RX 5700 XT' \
	RADEON_SCALED_SCAN_FIXTURE="$reference/pbd430a-block-20.bin" \
	RADEON_SCALED_SCAN_REPORT="$PWD/radeon-scaled-scan-full-ring.json" \
	RADEON_SCALING_KEY_DIR="$key_dir" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 35m \
	-modfile "$build/trained.mod" -run '^TestRadeonScaledScanTrainedTimeBranch$' .
rmdir "$key_dir"
```

### Carry the aligned scan across requests

The RX 5700 XT ran two encrypted requests through trained blocks 4 and 5. The client checked all 2,048 output values, with a maximum absolute error of 1.94 × 10⁻⁶. The evaluator encoded four position-specific projections, one per block per request. Both positions precede the first checkpoint save at position 32. The evaluator completed 136 GPU modulus-down conversions with zero fallbacks. [Split-session measurements](radeon-scan-split-session.json)

Apply the [split evaluator changes](radeon-staggered-scan.patch) after the balanced scan patch. In the [combined-key split test](radeon-modup.md#use-the-combined-key-in-a-split-session), use the block 4 and 5 fixtures from the 12-block export. Set `RADEON_COMPACT_TIME_BRANCH=1` and `RADEON_SCAN_WINDOW=32`. The aligned run leaves `RADEON_SCAN_STAGGER` unset.

## Schedule different renewal positions by block

The 24 blocks can start at different positions within the same 32-position window. The first interval is shorter for blocks with a nonzero offset. Each block starts with zero state and saves the checkpoint in its original units. The schedule assigns offset `floor(32 × block / 24)` to each zero-based block. [Schedule and replay results](radeon-scan-stagger.json)

A float64 replay used the trained scan coefficients for all 24,576 channels and deterministic bounded projection values over 97 positions. Across two complete cycles after startup, both schedules renewed 24 checkpoints per cycle. The aligned schedule put all 24 renewals at one position. The staggered schedule had at most one renewal per position. Its maximum readout error relative to the original recurrence was 1.11 × 10⁻¹⁶. The replay measures arithmetic and scheduling on CPU.

Set `adapted` to the same weights-only export to repeat the replay.

```bash
python3 results/screen_radeon_scan_stagger.py "$adapted/model"
```

### Verify staggered renewal on the Radeon

The RX 5700 XT ran eight encrypted positions through the trained time branch of block 20 at ring degree 65,536. The branch started at offset 26, saved its checkpoint at position 6, and renewed it once at position 7. All 8,192 branch values matched the reference, including positions 7 and 8 after renewal. The maximum absolute branch error was 2.56 × 10⁻⁸. The client also checked all 1,024 checkpoint values, with a maximum error of 2.30 × 10⁻⁸. All 34 modulus-down conversions ran on the Radeon. The device check covers one trained time branch. [Measured trace summary](radeon-staggered-scan-full-ring.json)

Apply the [staggered scan patch](radeon-staggered-scan.patch) after the [balanced scan patch](radeon-scaled-scan.patch). Set `RADEON_SCALED_SCAN_OFFSET_CHECK=1` when you repeat the Radeon test above. Use `-run '^(TestSplitScanWindowValidation|TestRadeonScaledScanTrainedTimeBranch)$'` to include the evaluator option checks. The patch also accepts `RADEON_SCAN_STAGGER=1` with `RADEON_SCAN_WINDOW=32` in split generation. Full-model staggered generation remains to be verified.

### Full-model attempt

The RX 5700 XT began a four-reply run on the two-token public prompt with both evaluation-key components mapped. The trace matched the planned block order and refresh counts through 19 of 120 block evaluations. The host monitor stopped the run after three consecutive samples above 10 MiB/s of swap traffic. The stop came before the first reply. Token parity and full-depth staggered renewal remain open. [Matched key-mapping check](radeon-mapped-key-components.json) · [Terminal trace summary](radeon-short-staggered-stop.json)

The last process samples showed swapped pages in both the client and the evaluator. Host available memory stayed above 19 GiB during those samples, and the shared memory group reported zero high-limit events. The trace identifies the trigger for the stop. It leaves the cause of the swap traffic unresolved.

A second run targeted the first reply with both prompt positions and all 24 blocks. It used direct rotation upload and a 6 GiB Go memory target. The swap guard stopped it after the first two block evaluations, before any token reply. The last process samples showed swapped pages in both processes. The trace verifies the first block's two refreshes and leaves full-depth staggered generation open. [First-reply stop measurements](radeon-first-staggered-reply-stop.json)

### Reuse fixed time input weights in the balanced scan

The static path applies the position-dependent public gain after the input projection. The learned input weights can be encoded once per block preparation and reused for all positions in that preparation. The gain uses one CKKS level. The output projection starts one level lower, so the resulting residual can enter the next block's existing refresh. The final model block retains its level-one output for the vocabulary projection.

Two paired CPU CKKS checks used a square projection drawn from eight learned channels in block 20. Both arms processed eight positions starting at offset 26, saved one physical checkpoint, and renewed it once. The static path performed zero position-specific projection encodes in both trials. The folded control performed eight. After adding the residual and refreshing it for the next block, the static path's largest absolute error was 1.76 × 10⁻⁶. The checks use a CPU projection evaluator at ring degree 1,024. [Measured values and test scope](radeon-static-balanced-scan.json)

Apply the [static scan evaluator patch](radeon-static-balanced-scan.patch) after the [bounded selector patch](radeon-vocabulary-router.md#combine-the-fourth-folds-two-polish-polynomials). Set `RADEON_SCAN_WINDOW=32` and `RADEON_SCAN_STATIC_PROJECTION=1` on the compact time evaluator. The current static mode uses aligned renewal and saves level-three checkpoints in the nonfinal blocks. The last block keeps a level-four checkpoint. For client-selected decoding, pass `--scan-window 32 --static-scan-projection` to the [full-generation verifier](verify-full-radeon.py). A synthetic transition covered all 24 saves and renewals. The matched full-ring Radeon time-branch check is queued.

To repeat the reduced CPU check, extract the trained submatrix and copy the patched scan files into an isolated Go module. The CPU projection implementation uses CKKS rotations and diagonal products. [Fixture extractor](extract-static-scan-fixture.py) · [CPU projection implementation](radeon-static-scan-cpu-model.go)

```bash
python3 "$patches/extract-static-scan-fixture.py" "$checkpoint" "$run/trained-8.json"
cp "$evaluator/ckks"/{go.mod,go.sum,compact_time_mix.go,scaled_scan.go,scan_window.go,time_gate_scale.go,scaled_scan_static_test.go} "$run/"
cp "$patches/radeon-static-scan-cpu-model.go" "$run/cpu_model.go"
RADEON_STATIC_SCAN_DEVICE="CPU CKKS projection" RADEON_STATIC_SCAN_FIXTURE="$run/trained-8.json" \
	CGO_ENABLED=0 GOMAXPROCS=2 go -C "$run" test -p 1 -v -count=2 -run '^TestStaticScaledScanProjection$' .
```

### Reuse fixed projections across replies

The compact projection archive retains the fixed input and readout for each nonfinal block. The final block retains its fixed readout and encodes its position-dependent input as before. Each entry is keyed by the model digest, projection layout and CKKS parameters. A warm preparation of the eight-channel block 20 fixture reused both static time projections. An invalid archive regenerated one entry and reused the other. The reduced CPU check compared 4,224 reconstructed and freshly encoded residues coefficient for coefficient. [Archive checks](radeon-static-scan-projection-cache.json)

Starting from the static scan evaluator above, apply the cache files and their integration with the scan.

```bash
git -C "$evaluator" apply --exclude=ckks/block.go --exclude=ckks/compact_time_mix.go \
	--exclude=ckks/split.go "$patches/radeon-compact-projection-cache.patch"
git -C "$evaluator" apply "$patches/radeon-static-scan-projection-cache.patch"
RADEON_STATIC_SCAN_FIXTURE="$run/trained-8.json" GOMAXPROCS=2 \
	go -C "$evaluator/ckks" test -p 1 -v -count=1 -run '^TestStaticScanArchiveReuse$' .
```

Set `RADEON_COMPACT_PROJECTION_CACHE_DIR` to a writable archive directory on the evaluator. For full-model client-selected runs, pass `--compact-projection-cache` to the verifier with the static scan, compact time mixing and packed channels. The verifier checks the archive counts and requires all subsequent replies to reuse their entries. A synthetic trace covered three replies across 24 blocks. The full-ring Radeon comparison and full-model latency measurement are pending. [Archive integration patch](radeon-static-scan-projection-cache.patch)

## Reproduce the coefficient screen

Use the weights-only files from the complete 24-block adaptation. Set `adapted` to the export directory. The screen reads the trained decay, gain, and direct readout coefficients. [Export the adapted model](radeon-5700xt.md#measure-the-full-12-block-adaptation)

```bash
python3 results/screen_radeon_scan_balance.py "$adapted/model"
```
