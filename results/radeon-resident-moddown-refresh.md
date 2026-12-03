# Radeon modulus conversion during CKKS refresh

The RX 5700 XT ran 34 modulus-down conversions per factored CKKS refresh. Each conversion reduces an intermediate from the extended modulus to the ciphertext modulus. The GPU path fuses the final basis conversion and reduction. Both paths use the Radeon for the same 22 key-switch products per refresh.

| Where modulus-down ran | Median refresh | Range | Median time in modulus-down |
|---|---:|---:|---:|
| CPU | 14.667 s | 13.638 to 15.343 s | 1.000 s |
| Radeon | 13.929 s | 13.653 to 14.113 s | 0.423 s |

The Radeon path won five of six timed pairs, with a median paired reduction of 4.88%. The benchmark alternated which path ran first after one warm-up pair. It reused three encrypted activations from trained block 4, the evaluation keys, and the Radeon key-switch buffers. The GPU conversion path had its own OpenCL context. The timer covered the complete refresh, including conversion transfers. Key setup and client checks ran outside the timer. [Timed pairs](radeon-resident-moddown-refresh.json)

The client checked 1,024 decrypted values per timed arm. The largest error against the fixture was 3.18 × 10⁻⁶. All 11,010,048 compared ciphertext residues matched between arms. The result met the criteria for a full-model check of at least five wins and a median paired reduction of at least 2%.

## Reproduce the refresh test

Prepare the factored evaluator and the trained block-4 fixture. Apply the modulus-down patch after `radeon-factored-state.patch`. Set `patches` to the repository's `results` directory and `reference` to the export's reference directory. Use the same OpenCL setup and Radeon heartbeat as the factored refresh benchmark. [Factored evaluator](radeon-5700xt.md#measure-factored-refresh-over-the-full-adapted-checkpoint) · [Modulus-down patch](radeon-resident-moddown-refresh.patch) · [Factored refresh benchmark](radeon-5700xt.md#factor-the-tuned-refresh-transforms)

```bash
git apply --check "$patches/radeon-resident-moddown-refresh.patch"
git apply "$patches/radeon-resident-moddown-refresh.patch"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=17GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_MODDOWN_LAYOUT=fused RADEON_DFT_FIXTURE="$reference/pbd430a-block-04.bin" \
	RADEON_MODDOWN_REPORT="$PWD/radeon-moddown.json" \
	go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 12m \
	-run '^TestRadeonResidentModDownRefresh$' .
```
