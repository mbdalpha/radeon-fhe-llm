# Paired CKKS refresh on the RX 5700 XT

The factored degree-65,536 evaluator refreshed two trained activations in one 2,048-slot ciphertext. The paired path applied one automorphism and projection to each output. The timed check decoded the original 1,024 slots of each output.

| Refresh path | Median | Range | GPU key-switch products |
|---|---:|---:|---:|
| Two separate refreshes | 30.457 s | 27.614–52.287 s | 44 |
| One paired refresh with output projections | 16.822 s | 15.260–17.776 s | 30 |

The paired path was faster in all six timed pairs, with a median paired reduction of 45.1%. Each pair used the same encrypted inputs and evaluation keys. The leading arm alternated after one warm-up pair. The timer includes both output projections. The client checked all 2,048 decrypted values in each timed arm against the checkpoint fixture. The largest paired error was 5.20 × 10⁻⁶. These timings cover two activation refreshes. [Raw pairs](radeon-paired-prefill-refresh.json)

## Check the wider layout in a trained block

A follow-up on the same RX 5700 XT ran trained block 15 with two consecutive encrypted inputs. The separate-refresh control matched the checkpoint fixture. After the paired refresh, the original 1,024 slots differed from the control by at most 5.74 × 10⁻⁶ in the real component at the first channel normalization input. Decoding the 4,096-slot layout exposed a much larger error at the same point. The real error exceeded 4.54 × 10⁷¹ in the original slots after normalization. The single-projection circuit therefore fails this decoder check. [Trained-block trace](radeon-paired-prefill-block-trace.json)

A second run used a full projection to restore the narrow layout before channel normalization. At the first position, the maximum difference across the expanded slots was 5.68 × 10⁻⁶ before normalization. The real difference reached 3.04 × 10⁻⁴ after normalization, beyond the trace's 2 × 10⁻⁵ threshold. Both final block outputs differed from the control by at most 4.06 × 10⁻⁶ in the real component. The trace stopped at block 15 after the intermediate discrepancy, so this run covers two outputs from one block. [Full-projection trace](radeon-paired-prefill-full-projection-trace.json)

## Pack two inputs at the original slot width

Pack one real activation into the real lane and the other into the imaginary lane. Scale the bootstrap's final SlotsToCoeffs transform by one half. Add the conjugate to extract the real lane. Subtract the conjugate and multiply by −i to extract the imaginary lane. Both outputs retain the original scale without a rescale. The paired evaluator uses the same bootstrap keys as the separate-refresh control.

Two CPU trials used fresh keys, synthetic inputs, and the production residual primes at ring degree 1,024. Each trial decoded all 512 physical slots per output, including the repeated positions outside the 128-slot input layout. Both outputs retained level 13 and scale 2³⁵. The check covers the paired refresh and extraction. [CPU results](radeon-complex-paired-refresh.json)

A reduced-ring follow-up used 128 trained channels from two consecutive block-15 positions. A continuous cosine improved the scalar fit at the same depth. It left the encrypted normalized-input error near 1.6 × 10⁻⁵. Applying the ideal sine to the encoded plaintext coefficients reproduced that error within 1.32 × 10⁻⁶ across both outputs. [Precision measurements](radeon-complex-paired-refresh.json)

Two CPU trials encoded the normalized inputs at half amplitude and compensated in the final SlotsToCoeffs transform. The largest error was 3.96 × 10⁻⁶. Both outputs retained level 13 at scale 2³⁵. [Half-amplitude measurements](radeon-complex-paired-refresh.json)

A CPU check at ring degree 4,096 folded the factor into the learned gain in block 15's fitted time normalization. It used two encrypted inputs with all 1,024 trained channels. The half-gain and full-gain paths both left level 6 and scale 2³⁵. One paired refresh restored both half-amplitude outputs to level 13. Across all 2,048 physical slots per output, the largest difference from the full-gain normalization was 7.09 × 10⁻⁶. [Composed check](radeon-complex-paired-refresh.json)

The wider-range normalization fallback on the same reduced ring remains open. Its inverse-square-root polynomial produced a larger error than the variance calculation. Increasing the internal amplitude from one to two reduced the error, while the half-gain check still exceeded its 2 × 10⁻⁶ tolerance. At amplitude four, the polynomial evaluator rejected the scale. These checks cover the CPU circuit. [Fallback measurements](radeon-complex-paired-refresh.json)

Run the [complex-pair test patch](radeon-complex-paired-refresh-test.patch) on the factored evaluator with the [combined modulus-raise build](radeon-modup.md#use-the-combined-key-in-a-split-session). Set `patches` to this repository's `results` directory. Set `evaluator` to the prepared evaluator tree and `modfile` to its module file with patched Lattigo.

```bash
git -C "$evaluator" apply "$patches/radeon-complex-paired-refresh-test.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count 2 -v -modfile "$modfile" \
	-run '^TestComplexPairedRefresh$' .
```

## Measure the original layout on Radeon

At ring degree 65,536, the paired path took a median of 13.177 s to refresh two trained activations. Two separate refreshes took 25.832 s. The paired path won all six timed pairs, with a median paired time reduction of 49.2%. [Timed pairs](radeon-complex-paired-refresh-device.json)

| Refresh path | Median | Range | GPU key-switch products | GPU modulus-down conversions |
|---|---:|---:|---:|---:|
| Two separate refreshes | 25.832 s | 25.754–26.497 s | 44 | 68 |
| One complex-paired refresh | 13.177 s | 12.704–13.490 s | 22 | 34 |

Each pair used the same encrypted inputs and bootstrap keys. The leading arm alternated after one warm-up pair. The timer covered both refresh calls in the separate arm and packing, refresh, and extraction in the paired arm. Extraction includes a CPU key switch using one additional conjugation key. This key contains 72 MiB of coefficient data at the measured parameters, before serialization metadata. Key setup and decryption ran outside the timer. Both arms used the fused Radeon modulus-down path with zero CPU fallbacks.

The test used the block input, time normalization output, and time residual at two consecutive positions of trained block 15. It encrypted each fixture activation at level zero under one test key. The six timed pairs repeat those three encrypted input pairs, once in each execution order. Each output retained 1,024 logical slots, its original scale, and the same level as the separate-refresh output. The test process decrypted all 32,768 physical slots per output. The largest paired error against the fixture was 7.00 × 10⁻⁶. The largest difference from the separate arm was 9.18 × 10⁻⁶.

Linux reported 67.7% `some` I/O pressure over the preceding 10 seconds at setup. The evaluator mapped the shared bootstrap keys from files. The within-pair comparison limits drift, and the reported times include the shared host's I/O conditions. This test generated the keys and evaluated both arms in one process.

A follow-up ran the original-width pairing inside trained block 15 on two consecutive encrypted positions. The channel normalization inputs differed from the separate-refresh control by at most 4.82 × 10⁻⁶ across the expanded slots. The channel normalization outputs differed by up to 3.03 × 10⁻⁴ and exceeded the trace's 2 × 10⁻⁵ limit. The two final block outputs differed by at most 3.78 × 10⁻⁶ and passed the fixture check. The stage failure stopped the trace before the next block and before recurrent checkpoint renewal. This integration run counted 22 Radeon key-switch products for paired refresh and 44 for the control. [Trained-block integration trace](radeon-complex-paired-prefill-trace.json)

### Measure normalization sensitivity to refresh error

Keeping separate refreshes for channel normalization carried both encrypted positions through block 15. Pairing the time normalization inputs in block 16 then exceeded the intermediate error limit at that site. The block-16 time normalization input difference was at most 6.17 × 10⁻⁶, and the output difference reached 8.76 × 10⁻⁴. Both final block outputs passed the fixture check. The trace stopped before checkpoint renewal. [Rerouted block trace](radeon-complex-paired-routed-trace.json)

A float64 check evaluated both fitted normalization circuits on the exact reference fixtures. The unperturbed results agreed with the stored reference within 9.73 × 10⁻⁸. The constructed input perturbations had the same maximum coordinate size as those in the encrypted traces. Those perturbations were sufficient to exceed the intermediate tolerance in all four cases. The calculation measures sensitivity to possible perturbations and leaves the actual CKKS perturbation directions unresolved. [Sensitivity results](radeon-normalization-sensitivity.json)

To repeat the check, use the reference fixtures and the fitted normalization records from the [five-position shared normalization export](radeon-5700xt.md#share-input-normalization-across-both-model-branches). Use block indices zero to two in the fit file for trained blocks 15 to 17.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
	python results/measure-radeon-normalization-sensitivity.py \
	--fixture-directory "$reference" --fits "$fits" \
	--channel-trace results/radeon-complex-paired-prefill-trace.json \
	--time-trace results/radeon-complex-paired-routed-trace.json \
	--output "$run/normalization-sensitivity.json"
```

### Screen every normalization site in the trained prefill

The full trained prefill screen covers all 35 pairs of normalization inputs across the 24-block checkpoint. It reproduces both positions' archived outputs within 5.33 × 10⁻¹⁵. With the existing 2 × 10⁻⁵ intermediate tolerance, the most tolerant site allows a conditional input error bound of 1.81 × 10⁻⁷. The corresponding bound across all sites is 1.80 × 10⁻⁸. Both use a Taylor bound on the normalization polynomial for complex coordinate perturbations. [Full prefill screen](radeon-prefill-paired-normalization-screen.json)

Even at one thirty-second of the largest paired-device difference, the screen finds a constructed perturbation above the intermediate tolerance at each site. This is a stress test of the trained plaintext normalization. It gives precision targets for future paired-refresh tests before normalization. [Paired-device differences](radeon-complex-paired-refresh-device.json)

Run the screen with the archived `block_N_wider` activations, their token report, and the matching [wider-normalization export](radeon-5700xt.md#verify-full-model-state-renewal-with-wider-normalization).

```bash
python results/screen-radeon-paired-normalization.py \
	--export "$wider" --activations "$archive" --activation-report "$activation_report" \
	--oracle results/tuned-radeon-factored-wider-prefill.json \
	--paired-device results/radeon-complex-paired-refresh-device.json \
	--out "$run/paired-normalization-screen.json"
```

### Pair two recurrent checkpoint renewals

The RX 5700 XT renewed saved encrypted state from trained blocks 16 and 17 together at position five. The test built both checkpoints with four preceding encrypted positions. The paired arm used 22 GPU key-switch products for the two renewals compared with 44 for separate refresh. The largest reference error was 3.17 × 10⁻⁶ across both arms. The largest difference between the arms was 1.02 × 10⁻⁵ across all 32,768 physical slots per output or checkpoint. Each block used its own fixture input at position five. The test ran both arms in one process with one key and reported correctness and work counts. The paired renewal path awaits integration into full generation. [Checkpoint measurements](radeon-adjacent-checkpoint.json)

Prepare the evaluator from revision `8318ba6` with the six [compact-generation patches](radeon-5700xt.md#full-tuned-generation-with-compact-time-mixing), then apply `exact-time-normalization`, `packed-channel-layout`, `ssm-parallel-branches`, `radeon-factored-state`, and `radeon-prefill-renewal-test` in order. Apply the [checkpoint test patch](radeon-adjacent-checkpoint-test.patch) to that tree. Use Lattigo v6.2.0 from the evaluator module. Set `export_dir` to the five-position export with its `reference` and `model` directories, and `fits` to its fit file. Compare the block-16 and block-17 fixture hashes with the measurement. Run with the same OpenCL loader and Radeon heartbeat as the other device checks.

```bash
git -C "$evaluator" apply "$patches/radeon-adjacent-checkpoint-test.patch"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=17GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_PREFILL_TRACE_FIXTURES="$export_dir" RADEON_VARIANCE_BIAS_FITS="$fits" \
	RADEON_PREFILL_TRACE_REPORT="$run/adjacent-checkpoint.json" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 24m \
	-run '^TestRadeonAdjacentCheckpointRenewal$' .
```

### Budget same-block input and checkpoint pairing

The compact time branch has both ciphertexts before it normalizes the incoming activation. A paired refresh can raise the input for normalization and renew the saved checkpoint for the scan. The residual still uses the original input ciphertext.

Run the [full-generation verifier](verify-full-radeon.py) with `--plan-input-checkpoint-pairing` on a factored separate-refresh trace. The verifier checks the tokens and the original refresh counts before listing the eligible block and position for each pair. The first block already receives a fresh input in this workload, so it remains outside the pairing plan.

The [verified four-reply trace](tuned-radeon-fused-moddown.json) renewed all 24 checkpoints at position five. The planner found 23 possible pairs. If all preserve the trained outputs, the renewal frame would use 36 model refreshes instead of the recorded 59. This estimate covers work counts. Full-model parity and latency remain open.

### Pair the input and checkpoint in a trained block

The RX 5700 XT ran trained blocks 16 and 17 over five encrypted frames. On the fifth frame, the paired build refreshed the input to block 17 and its saved recurrent checkpoint together. This reduced the two blocks' renewal-frame refresh count from three to two. The complete pilot used six refreshes with pairing and seven with separate refreshes.

Both sessions passed all 5,120 client-side reference checks. The largest hidden-value error was 2.42 × 10⁻⁶ across both. The paired run used 132 GPU key-switch products and 204 GPU modulus-down conversions. The separate-refresh run used 154 products and 238 conversions. Neither mode fell back to CPU modulus-down. The separate-refresh arm ran first, once per mode. [Measured work counts and fixture digests](radeon-input-checkpoint-pairing.json)

Prepare the [lookahead evaluator](radeon-encrypted-vocab.md#check-full-model-autonomous-generation) through `radeon-projection-lookahead.patch`. Use the combined modulus-raise Lattigo build from that recipe. Apply the [pairing patch](radeon-input-checkpoint-pairing.patch) and use the five-position fixtures above. Export `RADEON_TEST_FIVE_REPLIES=1` and point `RADEON_FIRST_FIXTURE`, `RADEON_FINAL_FIXTURE`, `RADEON_FIRST_MODEL`, and `RADEON_FINAL_MODEL` at blocks 16 and 17. Remap their normalization fit indices from 1 and 2 to 0 and 1. Set `RADEON_VARIANCE_BIAS_FITS` to that file.

Use the Radeon heartbeat, packed seeded enrollment, file-backed keys for both key components, and the fused modulus-down and combined modulus-raise settings from the lookahead evaluator recipe. Unset `RADEON_PREFETCH_PROJECTIONS`. Run each arm with the same source and settings.

```bash
git -C "$evaluator" apply "$patches/radeon-input-checkpoint-pairing.patch"
unset RADEON_PAIR_CHECKPOINTS
go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 19m \
	-modfile "$modfile" -run '^TestSplitSessionCarriesState$' . > "$run/control.log" 2>&1
export RADEON_PAIR_CHECKPOINTS=input
go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 19m \
	-modfile "$modfile" -run '^TestSplitSessionCarriesState$' . > "$run/candidate.log" 2>&1
python "$patches/verify-radeon-input-checkpoint-pairing.py" \
	"$run/control.log" "$run/candidate.log"
```

### Verify paired renewal during full autonomous generation

Prepare the lookahead evaluator and apply the pairing patch as above. Use the [full autonomous command and wider normalization export](radeon-encrypted-vocab.md#check-full-model-autonomous-generation). Enable `RADEON_PAIR_CHECKPOINTS=input` and `RADEON_TRACE_ENCRYPTED_FEEDBACK=1`. Unset `RADEON_PREFETCH_PROJECTIONS` and both single-batch diagnostics. Request four replies with `-generate 4` so the final reply consumes the saved recurrent state.

The verifier requires the four decoded tokens, all three encrypted feedback handoffs, and a paired refresh at every eligible block in the renewal frame. It reconciles the GPU counts with block, feedback, and sparse-selector refreshes. The wide selector uses a separate context. [Verifier](verify-radeon-autonomous-renewal.py)

```bash
python "$patches/verify-radeon-autonomous-renewal.py" --paired \
	--oracle "$oracle" --fits "$fits" \
	--trace "$run/evaluator.log" --replies "$run/client-replies.jsonl"
```

The RX 5700 XT completed all 120 block evaluations and all four full-vocabulary selections. The trace matched all three encrypted feedback handoffs and recorded 23 paired renewals. The final model frame used 36 refreshes. The separate-refresh control used 59 for that frame. The evaluator logged 5,434 GPU key switches and 8,398 GPU modulus-down conversions in the shared model and sparse-selector context, with zero fallbacks. [Verified execution trace summary](radeon-autonomous-paired-renewal-rejection.json)

The client rejected digit zero in the third radix-256 reply and withheld the entire batch. The run verifies the encrypted execution schedule. The four-token client parity check failed, and the ciphertext needed to diagnose the rejected digit was unavailable. The observed work counts can be reproduced with `--trace-only` in place of `--replies`. Use `--replies` to require matching client tokens.

Of the 9,840.49 recorded evaluator seconds, block preparation and evaluation accounted for 72.6%. Refreshes inside the blocks accounted for 33.9% of recorded time and are included in that 72.6%. Full-vocabulary selection accounted for 26.2%. These shares describe the rejected run with the serial selector.

For the [two-refresh packed selector](radeon-vocabulary-router.md#fit-the-packed-comparison-in-two-refreshes), apply its patch stack and the [precision patch](radeon-packed-tail-precision.patch) to the same paired evaluator. Set `RADEON_SELECTOR_TAIL=packed-shallow` and add `--selector-tail packed-shallow` to the verifier command. The verifier derives the prefix from the measured serial schedule and expects eleven wide and ten sparse refreshes per reply. The ordinary serial check expects eleven wide and seventeen sparse refreshes. Both checks require the same token, recurrent checkpoint, and encrypted feedback evidence.

The [signed-bit retry recipe](radeon-signed-bit-live-stages.md) captures scores, masks, and reply values on the same execution so the client can locate a mismatch after the evaluator exits.

### Reproduce the original-layout measurement

Use the [pinned evaluator recipe](https://github.com/mbdalpha/radeon-fhe-llm/blob/cb31059081e9fe65f4950d2d422f9bb165632730/results/radeon-encrypted-vocab.md#check-full-model-autonomous-generation) to prepare evaluator revision `8318ba6` and Lattigo v6.2.0 with the listed patches. Export the [full affine adaptation](radeon-5700xt.md#measure-the-full-12-block-adaptation) and set `reference` to its reference directory. Check the block-15 fixture digest against `fixture_sha256` in the [timed result](radeon-complex-paired-refresh-device.json). Use the same OpenCL environment and Radeon heartbeat as the evaluator recipe. Set `modfile` to the prepared module file and use an empty key directory on a local filesystem.

```bash
git -C "$evaluator" apply "$patches/radeon-complex-paired-refresh-device.patch"
run=$(mktemp -d)
mkdir "$run/key-mapping"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=11GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_DFT_FIXTURE="$reference/pbd430a-block-15.bin" \
	RADEON_BOOTSTRAP_KEY_DIR="$run/key-mapping" \
	RADEON_COMPLEX_PAIRED_REPORT="$run/paired-refresh.json" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 15m \
	-modfile "$modfile" -run '^TestRadeonComplexPairedRefresh$' .
```

## Refresh four independent activations together

At ring degree 1,024 on the CPU, one CKKS bootstrap restored four encrypted activations to level 13 at scale 2³⁵. Two complex pairs used two bootstraps, and four separate outputs used four. The four-input hybrid puts two activations in each complex pair, then gives the pairs separate coefficient positions within one ciphertext. It folds a factor of one quarter into the final SlotsToCoeffs transform. One shared spatial rotation separates the two pairs. A conjugation separates each pair's real and imaginary lanes.

The test decrypted all 2,048 physical slots across the four outputs in each extraction. The hybrid's largest errors were 1.12 × 10⁻⁶ for synthetic inputs and 1.21 × 10⁻⁷ for 32 channels from each of four trained block-15 activations. The all-spatial circuit also passed and used three shared extraction rotations. The test uses freshly encrypted inputs at level zero and checks the refresh and extraction. The complete normalization and recurrent path remains untested for these layouts. [CPU results and work counts](radeon-four-activation-refresh.json)

A CPU follow-up at ring degree 16,384 used all 1,024 channels of those four trained activations. All five layouts passed. The one-refresh hybrid used one spatial rotation and two conjugations and matched all 32,768 physical slots across its four outputs, with a largest error of 5.22 × 10⁻⁶. The trial used one fresh key and checked a single set of activations. [Full-width CPU results](radeon-four-activation-refresh.json)

At production ring degree 65,536, the hybrid's transform plan calls for 30 GPU giant-step key-switch products and 42 GPU modulus-downs for four inputs. Two complex pairs at the original width call for 44 and 68. The hybrid adds about 1.58 GiB of expanded refresh keys to the combined sparse and wide mapping. Its latency on the Radeon remains unmeasured. Four independent activations can occur during prompt processing. Successive output tokens depend on earlier replies.

### Reproduce the four-input CPU check

Set `patches` to the absolute path of this results directory. Prepare `lattigo` as in the [complete refresh comparison](radeon-modup.md#reproduce-the-complete-refresh-comparison), including its modulus-raise reuse and timing patches. Create a standalone test directory.

```bash
screen=$(mktemp -d)
git -C "$screen" init -q
git -C "$screen" apply "$patches/radeon-four-activation-refresh-test.patch"
go -C "$screen" mod init four-refresh
go -C "$screen" mod edit -require github.com/tuneinsight/lattigo/v6@v6.2.0 \
    -replace "github.com/tuneinsight/lattigo/v6=$lattigo"
go -C "$screen" mod tidy
env CGO_ENABLED=0 GOMAXPROCS=1 go -C "$screen" test -p 1 -v -count=1 \
    -run '^TestFourActivationRefresh$' .
```

Set `RADEON_QUAD_INPUTS` to a JSON file with four rows of 32 values to repeat the reduced-ring check on custom inputs. The trained check uses site 3 from positions 0 and 1 of both sequences in the [full affine adaptation](radeon-5700xt.md#measure-the-full-12-block-adaptation) block-15 fixture. The test patch also accepts four full 1,024-value rows through `RADEON_QUAD_FULL_INPUTS` with `-run '^TestFullWidthFourActivationRefresh$'`.

### Reuse the enrolled rotation keys

A CPU prototype ran the hybrid refresh using the keys for the existing 32-slot and 512-slot contexts at ring degree 1,024. The prototype used 19 Galois keys at the levels required by those contexts. The direct hybrid used the same keys plus eight. Both paths spent one bootstrap on all four outputs. The reused-key path used 29 ordinary key switches across the six DFT factors, including two switches for each of seven composed rotations.

The test decrypted every physical slot with fresh keys on one synthetic trial and two trained-fixture trials. The reused-key path's largest absolute errors were 1.15 × 10⁻⁶ and 1.32 × 10⁻⁷, respectively. The prototype uses an ordinary CKKS rotation for each hop. A hoisted GPU implementation needs separate work counts and timing for its composed rotations. [Raw CPU results](radeon-four-activation-reused-keys.json)

Use the four-input test directory and patched Lattigo source above. Apply the DFT hook to Lattigo and the reused-key test to the standalone test directory.

```bash
git -C "$lattigo" apply "$patches/lattigo-four-activation-dft-hook.patch"
git -C "$screen" apply "$patches/radeon-four-activation-reused-keys-test.patch"
env CGO_ENABLED=0 GOMAXPROCS=1 go -C "$screen" test -p 1 -v -count=1 \
    -run '^TestReusedKeysFourActivationRefresh$' .
```

Set `RADEON_REUSE_INPUTS` to the four-row JSON fixture for the trained check. For full-width inputs, use 1,024 values per row and `-run '^TestFullWidthReusedKeysFourActivationRefresh$'`.

## Reproduce the refresh test

Build the [factored evaluator](radeon-5700xt.md#measure-factored-refresh-over-the-full-adapted-checkpoint) and create the trained block-4 reference fixture from the same adapted checkpoint. Start the Radeon heartbeat from the full evaluator instructions. Set `patches` to the repository's `results` directory and `reference` to the export's reference directory.

```bash
git apply --check "$patches/radeon-paired-prefill-refresh.patch"
git apply "$patches/radeon-paired-prefill-refresh.patch"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=17GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_DFT_FIXTURE="$reference/pbd430a-block-04.bin" \
	RADEON_PAIRED_REFRESH_REPORT="$PWD/paired-prefill-refresh.json" \
	go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 15m \
	-run '^TestRadeonPairedPromptRefresh$' .
```
