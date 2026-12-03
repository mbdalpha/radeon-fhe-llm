# Paired CKKS refresh on the RX 5700 XT

The factored degree-65,536 evaluator refreshed two trained activations in one 2,048-slot ciphertext. Each activation returned to its original 1,024-slot layout. The paired path applied one automorphism and projection to each output before the client checked it. This removed the other activation's coefficients before either output could enter a later circuit.

| Refresh path | Median | Range | GPU key-switch products |
|---|---:|---:|---:|
| Two separate refreshes | 30.457 s | 27.614–52.287 s | 44 |
| One paired refresh with output projections | 16.822 s | 15.260–17.776 s | 30 |

The paired path was faster in all six timed pairs, with a median paired reduction of 45.1%. Each pair used the same encrypted inputs and evaluation keys. The leading arm alternated after one warm-up pair. The timer includes both output projections. The client checked all 2,048 decrypted values in each timed arm against the checkpoint fixture. The largest paired error was 5.20 × 10⁻⁶. These timings cover two activation refreshes. [Raw pairs](radeon-paired-prefill-refresh.json)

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
