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
