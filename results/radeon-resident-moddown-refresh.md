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

## Verify GPU modulus conversion through state renewal

Prepare the wider normalization export and the factored evaluator. Apply the modulus-down patch from the refresh test, then apply the generation patch. The generation patch selects the GPU conversion path inside the evaluator and logs conversion counts when the session closes. [Wider calibration and factored setup](radeon-5700xt.md#verify-full-model-state-renewal-with-wider-normalization) · [Generation patch](radeon-moddown-generation.patch)

```bash
git apply --check "$patches/radeon-moddown-generation.patch"
git apply "$patches/radeon-moddown-generation.patch"
go -C ckks build -p 2 -o radeon-ckks .
```

Set `RADEON_GPU_MODDOWN=fused` and `RADEON_TEST_FACTORED_BOOTSTRAP=1` in the full-generation command. Keep `RADEON_GPU_REFRESH=1`. Use `tuned-radeon-factored-wider-prefill.json` as the oracle for the two-token public prompt and its four reference replies. The client keeps the secret key and selects the next token locally. [Full-generation command](radeon-5700xt.md#run-the-full-adapted-checkpoint) · [Prompt and token oracle](tuned-radeon-factored-wider-prefill.json)

```bash
python3 "$patches/verify-full-radeon.py" --exact-time --packed-channel \
	--parallel-plan "$patches/tuned-radeon-factored-wider-prefill.json" \
	--factored-bootstrap --gpu-moddown fused adapted-tokens.jsonl adapted-evaluator.log
```

The verifier checks four tokens against the plaintext oracle, the block and checkpoint schedules, and 34 GPU modulus conversions per refresh. With 199 refreshes, the expected total is 6,766 conversions and zero CPU fallbacks.
