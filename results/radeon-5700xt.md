# RX 5700 XT verification results

These runs use the public 405M-parameter FHE-SSM checkpoint and a Mesa Rusticl OpenCL driver. The test processes generate their keys locally and use public input fixtures. Error limits apply to these experiments.

## Full checkpoint next-token prediction

The evaluator ran all 24 encrypted blocks for a one-token prefix. The client decrypted the final hidden vector and verified all 1,024 values. The maximum absolute error was 1.13 × 10⁻⁴ and the relative RMS error was 0.0392%. The client applied the vocabulary head and selected token ID 806, which matched the plaintext reference.

The cold run took 25 minutes 45 seconds from subprocess launch to client verification. It included evaluation-key generation and transfer over a pipe, all 24 blocks' weight preparation, and 95 CPU refreshes. The timer started after the client loaded the readout and reference fixtures. The result covers a single prediction.

### Full checkpoint at ring degree 65,536

The evaluator ran all 24 encrypted blocks for each of two generated tokens. Starting from the public prefix `The` (token ID 510), the client generated ` first` and ` time` (IDs 806 and 673). Both tokens matched the native checkpoint. The client held the decryption key, applied the vocabulary head, and encrypted the first generated token's embedding for the second request. The evaluator kept the encrypted recurrent state between requests.

A local build selected the larger-ring parameters and used compact encoding for the weight diagonals. In one run, the first token took about 45 minutes 38 seconds, including evaluation-key setup and transfer over a local pipe. The next token took about 43 minutes 32 seconds in the same session. Each token used 95 CPU ciphertext refreshes. The RX 5700 XT evaluated the learned projections through OpenCL.

## Bootstrap parameter comparison

The measured bootstrap uses ring degree 32,768 and an extended modulus of about 1,245 bits. Lattigo extends the client's weight-192 ternary secret into that modulus to create bootstrap evaluation keys. The published estimate sets a 712-bit modulus limit for this ring degree and secret distribution at the 128-bit target. The measured profile exceeds that limit. [Lattigo key generation](https://github.com/tuneinsight/lattigo/blob/v6.2.0/circuits/ckks/bootstrapping/keys.go) · [Published parameter estimates](https://github.com/jdumezy/rlwe-params/blob/2eb0e137e2874b03167956eeeb32d34632be41fe/tables/128bits_security.md)

Run `ckks/radeon-ckks -parameters` to print the exact primes and secret weights for both profiles. The 65,536-degree candidate keeps all 12 residual modulus primes and uses four auxiliary primes for residual keys and six for bootstrap keys. This reduces the number of RNS decomposition digits from six to three for residual keys and from six to four for bootstrap keys.

| Key exposure | Candidate modulus bits | Published limit at the 128-bit target |
|---|---:|---:|
| Residual, weight 192 | 647.00 | 1,436 |
| Bootstrap, weight 192 | 1,367.00 | 1,436 |
| Encapsulation, weight 32 | 104.00 | 265 |

These are comparisons against the pinned estimates for Gaussian error with standard deviation 3.2 and unlimited samples.

The 65,536-degree profile restored the full residual modulus chain for a trained block's 1,024-value activation at level zero, at level one, and at level one with a scale 1.017 times the default. The largest absolute error across the three refreshes was 1.37 × 10⁻⁶.

A two-token block trial generated projection weights and evaluation keys with a 13 GiB Go memory target. The trial reached its nine-minute timeout before the first block verification result.

A one-token retry with a 15 GiB Go memory target passed 5,120 checks across the two normalization sites, recurrent scan, time-mix residual, and block output. The final output's maximum absolute error was 2.36 × 10⁻⁵. The block step took 82.59 seconds, including 39.90 seconds for three CPU refreshes. Weight encoding took 10.37 seconds and key setup took 32.00 seconds. The retry changed both the memory target and the sample count, so the cause of the earlier timeout remains open.

```bash
RADEON_BLOCK_FIXTURE="$PWD/pretrained/work/pbd430a-chain.bin" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -run '^TestLargerRingRefreshControl$' .
```

## Two consecutive blocks and two tokens

Both blocks carried encrypted recurrent state into the second token. The second block used the first block's ciphertext directly. All 20,480 checked values passed across the two normalization sites, recurrent scan, time-mix residual, and block output. The final hidden state's maximum absolute error was 9.74 × 10⁻⁶.

The single profiled run took 207.8 seconds for four encrypted block steps. CPU refresh accounted for 93.4 seconds of that evaluator time. Weight preparation, key setup, and the final plaintext checks are outside that timing. The CPU profile identified number-theoretic transforms and RNS decomposition in key switching as substantial costs. These timings describe the tested blocks.

## Fixed prefix with a separate evaluator

A subprocess evaluated two encrypted tokens through the first two trained blocks. It loaded weights-only files and received evaluation keys and encrypted embeddings over a pipe. The client decrypted the two final hidden vectors and checked all 2,048 values. The maximum absolute error was 8.85 × 10⁻⁶. The evaluator also rejected a fixture containing plaintext reference activations when passed as model weights.

## Encrypted state across separate requests

The client sent two encrypted embeddings in separate requests to the same evaluator subprocess. The evaluator kept the encrypted state across both requests and ran each through the first two trained blocks. The client checked all 1,024 final hidden values per request. The maximum absolute errors were 9.59 × 10⁻⁶ and 7.04 × 10⁻⁶, respectively.

Run `TestSplitSessionCarriesState` with the two endpoint fixtures from the two-block check. Set `RADEON_FIRST_FIXTURE`, `RADEON_FINAL_FIXTURE`, `RADEON_FIRST_MODEL`, `RADEON_FINAL_MODEL`, and `RADEON_TEST_GPU` to the corresponding absolute paths and device name.

## Radeon NTT

The device comparison matched 8,126,464 RNS coefficients against Lattigo across three active modulus levels. The resulting six rotations of encrypted model activations matched the CPU ciphertexts exactly.

The experimental device transform path also ran the encrypted 4,096-wide channel-mix branch. It performed 114 forward polynomial transforms on the Radeon and passed all 2,048 output checks across two inputs. The largest absolute output error was 3.52 × 10⁻⁶.

## Channel-mix rotation experiment

The experiment adds the same output groups from the four channel tiles before their shared CKKS rotation. It removes 93 key-switched rotations per block. A separate profile of four original block steps attributed 21.1 of 29.3 channel-mix CPU seconds to giant-step rotations across the channel projections.

The benchmark ran five interleaved pairs in fresh processes on the Radeon. Each run evaluated the same trained block's encrypted channel input and checked all 1,024 output values. The timer covered channel evaluation, including OpenCL transfers. Weight encoding, key generation, and the client checks happened outside the timer.

| Pair | Original channel mix | Sum before rotation |
|---|---:|---:|
| 1 | 15.78 s | 14.39 s |
| 2 | 15.48 s | 14.46 s |
| 3 | 15.47 s | 14.48 s |
| 4 | 15.40 s | 52.80 s |
| 5 | 64.75 s | 52.12 s |
| Median | 15.48 s | 14.48 s |

The largest absolute errors were 3.53 × 10⁻⁶ and 3.51 × 10⁻⁶, respectively. Timing varied more than the median difference, so the cold speed comparison is inconclusive.

The follow-up alternated the two circuits in one process with the same ciphertext, keys, and OpenCL context. Across five pairs after warm-up, the median fell from 55.56 s to 44.17 s. The ranges were 51.06–60.76 s and 42.41–51.91 s. The change was faster in every pair, with paired savings of 7.17–13.15 s. All 10,240 timed output checks passed within 3.52 × 10⁻⁶ maximum absolute error. This measures the channel mix of one trained block.

The shared rotations also passed a complete trained-block check at ring degree 65,536. The Radeon ran two consecutive encrypted positions in one sequence. The client checked all 10,240 values at the two normalization sites, recurrent scan, time-mix residual, and block output. The largest absolute error was 2.39 × 10⁻⁵ at the final output and 7.41 × 10⁻⁸ in the recurrent scan. The complete block used three CPU refreshes per position. [Full-block measurements](radeon-shared-rotation-block.json)

```bash
RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  ckks/radeon-ckks -block pretrained/work/pbd430a-chain.bin -count 2 \
  -block-log-n 16 -gpu 'RX 5700 XT' -report shared-rotation-block.json
```

### Packing the paired input projections

The paired key and receptance projections share baby-step rotations across all four channel tiles. Increasing only their packing from 32 to 64 baby steps reduces their key-switched rotations from 155 to 123 and halves their OpenCL group launches from 128 to 64. The output projections keep 32 baby steps. The candidate adds 31 distinct Galois keys to the block's 64-key set and doubles the paired upload buffer from 112 MiB to 224 MiB at degree 32,768.

On the RX 5700 XT, the median for the full channel-mix branch fell from 7.92 s to 6.10 s across five alternating pairs after warm-up. The candidate saved 1.55–2.07 s in each pair. The two variants used the same encrypted activation, evaluation key set and checkpoint weights. Each variant used an OpenCL context sized for its paired projection and both shared the output projection context. The timer covered evaluation and device transfers. Setup and the client-side reference checks ran outside the timer. The client checked all 10,240 timed output values with maximum absolute error below 3.52 × 10⁻⁶. The result covers one activation of one trained block. Full-model latency and the effect on key transfer remain unmeasured. [Paired measurements](radeon-channel-packing.json)

A second run through the repository test used a fresh key set and the same activation. It passed another 10,240 timed output checks at the same tolerance. The median fell from 8.00 s to 6.33 s, and the 64-step variant was again faster in all five pairs. [Repeat measurements](radeon-channel-packing.json)

With the checkpoint fixture exported and OpenCL configured, run the opt-in test from the repository root.

```bash
RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=12GiB \
  RADEON_PACKING_FIXTURE="$PWD/pretrained/work/full/pbd430a-block.bin" \
  RADEON_PACKING_REPORT="$PWD/radeon-channel-packing.json" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -run '^TestRadeonPairPacking$' .
```

The [complete-block experiment](radeon-channel-pack64.patch) ran at ring degree 65,536 on the Radeon. It generated the 31 additional rotation keys at CKKS level 6, the level used by the paired projections. The client checked all 10,240 values at five sites over two consecutive encrypted positions, including the recurrent scan and block output. The largest absolute errors were 9.20 × 10⁻⁸ in the scan and 2.32 × 10⁻⁵ at the output. Each position used three CPU refreshes.

The residual evaluation keys have a serialized size of 3.99 GB with the new packing. The original keys account for 3.27 GB and the 31 additional keys account for 715 MB. At the original key level, those 31 keys would add 1.56 GB, calculated from the full-level key size and Lattigo's per-entry overhead. Restricting them to level 6 cuts that increment by 54%. The run measured one block with a local client-side verifier. Full-model latency and key transmission time still need measurement. [Complete-block measurements](radeon-channel-pack64-block.json)

Start from revision `f077b91f6fac8fa6ae3dde94b967a23433440209` for the standalone `-block` experiment. Save the patch from this page and build with the OpenCL loader. Use the same trained checkpoint fixture as the shared-rotation block check.

```bash
git apply results/radeon-channel-pack64.patch
go -C ckks build -p 2 -o radeon-ckks .
RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  ckks/radeon-ckks -block pretrained/work/pbd430a-chain.bin -count 2 \
  -block-log-n 16 -gpu 'RX 5700 XT' -report channel-pack64-block.json
```

The split client can request the wider packing with `-wide-channel-packing`. It appends the scoped rotation keys to the existing evaluation key set and uses the same ciphertext framing. The separate evaluator reads the key set and uses 64 steps if it has all the required rotations at the appropriate levels. Existing clients send the original keys and select 32 steps.

On the RX 5700 XT at ring degree 65,536, each packing mode passed a two-request test through the first two trained blocks. In each session the client kept the secret key and checked 2,048 output values against the reference. These sessions check correctness and compatibility. Full-model latency for the option still needs measurement. [Split-session results](radeon-channel-packing-split.json)

To reproduce either session, use the fixture and model settings from [the two-request test](#encrypted-state-across-separate-requests). Set `RADEON_BLOCK_LOG_N=16`, and set `RADEON_WIDE_CHANNEL_PACKING=1` for the wider session.

## Compact encoding of weight diagonals

The evaluator encodes each 1,024-slot weight diagonal at degree 2,048 with the ciphertext's active modulus primes and scale. The OpenCL kernel uses these compact coefficients at the original ciphertext degree.

Five alternating pairs per ring size measured preparation of one trained time-mix projection. All 23,068,672 RNS coefficients matched the full-ring encoding in each comparison. One paired channel projection per ring size independently matched all 14,680,064 coefficients.

| Ciphertext ring degree | Full-ring encoding median and range | Compact encoding median and range |
|---|---:|---:|
| 32,768 | 1.347 s (1.318–1.426 s) | 0.559 s (0.527–0.610 s) |
| 65,536 | 2.134 s (2.102–2.153 s) | 0.581 s (0.565–0.592 s) |

These timings include packing the weight diagonals. The encrypted evaluation runs after preparation.

The compact encoder also passed the two-request session test at ring degree 65,536. A separate evaluator carried encrypted state through two trained blocks and returned each response as ciphertext. The client checked all 2,048 output values. Maximum absolute error was 1.39 × 10⁻⁵ on the first request and 1.36 × 10⁻⁵ on the second.

## Radeon key-switch multiplication

The Radeon evaluated the key-switch dot product used by CKKS bootstrap rotations at degree 65,536. Each device run matched 3,801,088 RNS words against Lattigo modulo the corresponding prime. The input came from a trained checkpoint activation.

| Path | Median over five runs | Range |
|---|---:|---:|
| Lattigo on CPU | 26.557 ms | 26.422–26.915 ms |
| Radeon with key transfer per run | 19.202 ms | 19.119–19.885 ms |
| Radeon with key already on device | 12.609 ms | 11.924–12.736 ms |

The device timings include the transfers for each path. The timed operands were already decomposed and packed.

### Complete refresh on a trained activation

An experimental bootstrap compared CPU evaluation with Radeon key-switch multiplication, with and without Radeon forward transforms. Six rounds rotated the order of the three variants. Each iteration refreshed the same encrypted activation at ring degree 65,536. The timer covered the whole refresh after initial evaluator and key setup, including any lazy per-path setup. All 18 results restored the requested level and matched the CPU ciphertext coefficient by coefficient modulo each prime. The maximum absolute error after decryption was 1.52 × 10⁻⁶.

| Complete refresh path | Median | Range |
|---|---:|---:|
| CPU | 15.387 s | 13.402–17.111 s |
| Radeon key-switch multiplication | 21.149 s | 16.482–24.111 s |
| Radeon key-switch multiplication and forward transforms | 15.759 s | 14.287–22.890 s |

Each Radeon variant evaluated 36 key-switch products per refresh. With forward transforms on the device, host decomposition took 2.64–9.66 seconds and operand packing took 0.95–1.05 seconds per refresh. Transfers and the measured kernels took 0.54–0.74 seconds. The forward-transform variant showed no reliable speedup across these trials, and the full checkpoint uses CPU refreshes.

### Host decomposition and Radeon wake-up

A follow-up tested serial and two-worker host decomposition before the same Radeon key-switch multiplication. It kept the ciphertext and keys fixed and rotated the order with the full CPU refresh. The first round warmed each path. All 18 results restored the requested level and matched the CPU ciphertext residue by residue. The largest decrypted error was 1.15 × 10⁻⁶.

| Refresh path | Median over five timed rounds | Range |
|---|---:|---:|
| CPU | 16.205 s | 13.791–17.553 s |
| Radeon with serial host decomposition | 21.614 s | 16.698–25.343 s |
| Radeon with two-worker host decomposition | 22.181 s | 14.794–23.588 s |

Median decomposition time was 4.179 seconds with one worker and 2.335 seconds with two. The complete refresh timings did not establish a speedup. The Radeon used automatic runtime suspend with a five-second idle delay. During the final serial-host trial, the device spent about 6.91 seconds resuming, and the group's input transfer, kernel execution, and readback took 7.387 seconds in total. Future offload comparisons need to account for the device's runtime power state.

### Complete refresh with the Radeon awake

The same refresh comparison ran with a separate OpenCL process submitting and verifying a two-element addition every two seconds. The GPU began suspended under its automatic power policy. It was active at every one of 1,318 power-state samples over 329.7 seconds, and it suspended again after the helper exited.

| Refresh path | Median over five timed rounds | Range |
|---|---:|---:|
| CPU | 16.914 s | 13.384–19.313 s |
| Radeon with serial host decomposition | 17.046 s | 14.236–17.177 s |
| Radeon with two-worker host decomposition | 15.624 s | 14.955–16.778 s |

All 18 refreshes, including warm-ups, agreed residue by residue. The largest decrypted error was 1.22 × 10⁻⁶. The two-worker Radeon path finished faster than the CPU in four of five timed rounds, with a 7.6% lower median. Its measured transfer, kernel, and readback times ranged from 0.341 to 0.349 seconds per refresh. The timings cover one encrypted activation and one set of keys. Full-model generation still uses CPU refreshes.

### Retain refresh keys in Radeon memory

The evaluator cached 36 key buffers across three OpenCL buffer shapes. They occupied 2.78 GiB on the RX 5700 XT. All 180 timed key-switch products hit the cache. The streamed path uploaded 2,850 MiB of keys per timed refresh, and the resident path uploaded zero after warm-up.

The CPU, streamed, and resident paths evaluated the same encrypted activation within each of six rounds. Each round used a different trained activation. The first round warmed each path. All 18 outputs matched residue by residue, with a maximum decrypted error of 1.34 × 10⁻⁶.

| Refresh path | Median over five timed rounds | Range |
|---|---:|---:|
| CPU | 16.045 s | 15.037–18.610 s |
| Radeon with streamed keys | 20.825 s | 13.291–23.153 s |
| Radeon with resident keys | 21.256 s | 12.416–22.210 s |

Runtime power was uncontrolled. Transfer, kernel, and readback time for the resident path ranged from 0.376 to 8.33 seconds per refresh. The spread exceeded the median difference between the Radeon paths. The benchmark establishes the reduction in uploads. The effect on refresh latency with the Radeon awake remains open.

### Precision for a smaller refresh transform

The original split transform put two factors on one 49-bit prime. Modular reduction amplified the resulting error. Within each CPU comparison, the candidates refreshed the same three encrypted checkpoint activations. Three separate primes distributed the original coefficient-transform modulus budget more evenly and still exceeded the 2 × 10⁻⁵ absolute error limit.

The candidate uses three 44-bit coefficient-transform primes and two primes for the inverse transform. It restored the output level and scale for all three activations. Its largest absolute error was 2.61 × 10⁻⁶ at ring degree 8,192. The candidate required 24 rotation keys in this diagnostic. This ring was used to test numerical behavior with public fixtures. [Screen results](radeon-refresh-layout-screen.json)

At ring degree 65,536, the candidate passed 10,240 value checks across two consecutive positions of one trained block. The Radeon evaluated the projections and the CPU ran three CKKS refreshes per position. The maximum absolute error was 2.44 × 10⁻⁵ at the block output and 2.44 × 10⁻⁷ in the recurrent scan. The serialized refresh keys occupied 4,715,526,373 bytes. The two measured steps cover one run of the candidate. A matched latency comparison remains open. The report includes a lookup against published modulus bounds for the three ciphertext exposures. Use public inputs with this experimental profile. [Complete-block measurements](radeon-refresh-layout-block.json)

Apply the [refresh layout patch](radeon-refresh-layout-block.patch) and build with the OpenCL loader. Use the same trained fixture as the shared-rotation block check.

```bash
git apply results/radeon-refresh-layout-block.patch
go -C ckks build -p 2 -o radeon-ckks .
RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  ckks/radeon-ckks -block pretrained/work/pbd430a-chain.bin -count 2 \
  -block-log-n 16 -gpu 'RX 5700 XT' -report refresh-layout-block.json
```

### Seven auxiliary primes for refresh

The degree-65,536 refresh comparison kept the smaller transform layout and split the same nominal 366 auxiliary modulus bits over seven primes. The highest bootstrap level used four decomposition digits, down from five with six primes. Both layouts used 27 rotation keys. The seven-prime refresh keys occupied 3.89 GB, a reduction of 821 MB.

Each round timed both layouts on the same ciphertext. The test alternated which layout ran first and reserved the first round for warm-up. It timed complete CPU refreshes after the keys and evaluators were ready. All 12 outputs, including the warm-ups, returned the expected level and scale and passed 12,288 decrypted value checks. The largest absolute error was 2.96 × 10⁻⁶.

| Auxiliary primes | Median over five timed rounds | Range |
|---|---:|---:|
| Six | 14.116 s | 12.999–15.471 s |
| Seven | 13.644 s | 11.673–15.787 s |

Seven primes finished sooner in three of five pairs. The median paired reduction was 1.1%, and the variation leaves the latency effect inconclusive. The key size is the serialized refresh bundle. The residual keys are separate. [Matched refresh measurements](radeon-refresh-primes.json)

The seven-prime layout also passed 10,240 value checks across two consecutive positions of a trained Radeon block. The maximum absolute error was 2.22 × 10⁻⁵ at the block output and 2.42 × 10⁻⁷ in the recurrent scan. The Radeon ran the projections and the CPU ran three refreshes per position. This run checks block accuracy with the smaller keys. Full-model latency remains open.

Apply the [benchmark patch](radeon-refresh-primes-benchmark.patch) and run the test with the trained block fixture and the OpenCL loader.

```bash
git apply results/radeon-refresh-primes-benchmark.patch
RADEON_DFT_FIXTURE="$PWD/pretrained/work/pbd430a-chain.bin" \
  RADEON_DFT_REPORT="$PWD/refresh-prime-latency.json" GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 9m \
  -run '^TestRefreshAuxiliaryPrimeLatency$' .
```

For the Radeon block check, apply the [seven-prime layout patch](radeon-refresh-primes-layout.patch) to the base checkout and rerun the previous section's block command. The patch changes the degree-65,536 layout. Use public inputs with this experimental profile.

### Saving a refresh in channel normalization

A separate experiment added a plaintext bias directly to the encrypted variance before evaluating the normalization polynomial. At ring degree 65,536, one trained block-3 activation needed two refreshes with this change and three with the original normalization. Both paths passed all 5,120 decrypted value comparisons using the same input ciphertext and keys. The revised path's final output differed from the plaintext fixture by at most 3.70 × 10⁻⁵. This pair establishes the refresh count for one activation. Checkpoint-wide cost and ciphertext accuracy remain unmeasured with this parameter set.

A two-block session compared the original normalization with a revision that also aligned the channel projection's CKKS input scale. Both variants used the same degree-65,536 parameters, two requests, and a separate evaluator that retained encrypted recurrent state. The original used 14 refreshes in total. The revised variant used 10. Its two replies matched all 2,048 reference values with a maximum absolute error of 1.44 × 10⁻⁵. An earlier variant that omitted the scale alignment exceeded the session's 5 × 10⁻⁵ tolerance on the first reply. The two-block result measures refresh counts. Full-checkpoint accuracy and latency with the revision remain unverified.

## First-layer compression

On three held-out plaintext prompts, a rank-256 output basis for the first learned projection preserved all 18 greedy token choices. The Radeon then evaluated the compressed projection on 33 encrypted activations. All 33,792 output slots matched the compressed plaintext reference within 7.3 × 10⁻⁹. The projection used 256 diagonals and 30 rotation keys. The token comparison covers those three prompts.

## Reduced-depth readout

The plaintext probe fit an affine map from an earlier block's normalized hidden state to the full 24-block teacher's final normalized hidden state. It used 2,048 positions for fitting and 512 held-out positions from a disjoint section of Tiny Shakespeare. A successful map could run as part of the client readout and save encrypted blocks. Halo's teacher distillation motivated the probe. [Halo teacher distillation](https://github.com/whitecircle/halo/blob/main/agent-docs/reference/configuration-reference.md#teacherdistillationconfig)

The best variant kept 20 blocks and matched 285 of 512 teacher choices. Its perplexity was 145.6, compared with 59.4 for the full checkpoint on the same tokens. This result leaves the full checkpoint as the reference for encrypted evaluation.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python pretrained/distill_depth.py
```

## Instruction fine-tuning

An RTX 4090 trained the original 405M polynomial checkpoint with a batch size of two, a 512-token context, and a learning rate of 3 × 10⁻⁵. Each fine-tune started from the same pretrained weights. The replay runs used one batch from the WikiText-103 training split every fourth step. The short replay run saw the same 184,383 assistant target tokens as the chat-only run. The longer replay run saw 1,473,930 assistant target tokens and 817,600 WikiText training tokens.

| Checkpoint | Steps | Assistant perplexity | WikiText-103 perplexity |
|---|---:|---:|---:|
| Pretrained | 0 | 28.26 | 25.65 |
| Chat only | 300 | 12.23 | 29.58 |
| Chat with text replay | 400 | 12.41 | 24.79 |
| Chat with text replay | 3,200 | 8.80 | 26.64 |

The evaluations scored the same 39,514 assistant tokens and 65,408 WikiText tokens for each checkpoint. The samples came from the datasets' test splits. On ten questions that requested short answers, each checkpoint scored zero exact first-line matches under greedy decoding. The pretrained and 3,200-step models also scored zero on ten additional questions. The longer run answered some geography questions correctly in full sentences and still made basic factual errors, including naming Earth as the largest planet. [SmolTalk data](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) · [WikiText data](https://huggingface.co/datasets/Salesforce/wikitext)

```bash
python pretrained/finetune.py --out pretrained/work/long-replay \
  --steps 3200 --batch 2 --context 512 --eval-rows 128 --text-replay-every 4
python pretrained/probe_chat.py pretrained pretrained/work/long-replay --confirm
```

The 3,200-step checkpoint has weight archive SHA-256 `5c9fabe1b3fbaab3c9f670b6263a6dfa7ccd474353eed62e81e0c7a3ebdc9719`.

### SmolTalk2 instruction mix

An NVIDIA L4 ran a second 3,200-step fine-tune from the original weights using the Tülu 3 instruction-following and OpenHermes subsets of SmolTalk2. Both runs used BF16, a batch size of two, a 512-token context, a learning rate of 3 × 10⁻⁵, and one WikiText replay batch every fourth step. The runs each scored 817,600 WikiText training tokens. The earlier recipe scored 1,473,930 assistant training tokens, and the SmolTalk2 recipe scored 960,515.

| 3,200-step recipe | Held-out assistant perplexity | Held-out WikiText-103 perplexity | Exact first lines on 20 questions |
|---|---:|---:|---:|
| SmolTalk with text replay | 8.80 | 26.64 | 0 |
| SmolTalk2 mix with text replay | 17.43 | 26.53 | 1 |

Both recipes scored the same 39,514 held-out assistant tokens and 65,408 held-out WikiText tokens. The SmolTalk2 model matched one of the ten initial questions and zero of the ten additional questions. This comparison covers plaintext evaluation. [SmolTalk2 data](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2)

```bash
python pretrained/finetune.py --out pretrained/work/smoltalk2 \
  --instruction-mix smoltalk2 --steps 3200 --batch 2 --context 512 \
  --eval-rows 128 --text-replay-every 4
python pretrained/probe_chat.py pretrained pretrained/work/long-replay \
  pretrained/work/smoltalk2 --confirm
```

The SmolTalk2 weight archive has SHA-256 `c2d2d6dca2623c6a96c0113f18389ed199d20c38607b9e8e175c62850138d186`.

### Encrypted first-block verification

The RX 5700 XT evaluated the first block of the 400-step and 3,200-step checkpoints at ring degree 65,536. For each checkpoint, the verifier compared five internal and output states across two consecutive inputs. All 10,240 decrypted values passed for each checkpoint. The largest final-output differences were 2.26 × 10⁻⁵ and 2.41 × 10⁻⁵, respectively. Each input used three CPU refreshes and Radeon projections.

The 400-step weight archive has SHA-256 `c31b2d6d1229f014e2e97a1a892dfdac3d7bb23528d00a8eb6ee58fffd1d5ff7`. The exported block fixture hashes are `2b7b7df548e20a979ec9e0b683336a63fc4a1051abcd6bb9706ff054aeed799f` for 400 steps and `2e740252ed9581e24795b6be7a94bac108ca00ace52dc25be1c56c3ebebdb446` for 3,200 steps. Full encrypted generation results above use the pretrained checkpoint.

### Full tuned export in plaintext

All 24 blocks of the 3,200-step checkpoint passed a comparison against the native recurrent model. The first exported fixture was byte-for-byte identical to the fixture used in the encrypted check. Across 301,056 plaintext values, the largest absolute difference was 1.02 × 10⁻⁷. The export matched all six greedy choices from the fixed prefixes. Starting from token 510, the native tuned model generated IDs 806 and 369. Those two IDs provide the reference for encrypted generation with the tuned weights.

### Full tuned encrypted generation

With ciphertext refresh on the CPU, the RX 5700 XT evaluator completed all 24 blocks for each of two encrypted replies. Starting from the encrypted embedding of token 510, the client selected IDs 806 and 369, both matching the native tuned checkpoint. The three IDs decode to `The first was`. The client encrypted its first token's embedding for the second request. The same evaluator carried the encrypted recurrent state between requests.

| Reply | Encrypted blocks | CPU refreshes | Wall time | Sampled Radeon compute | Greedy logit margin |
|---|---:|---:|---:|---:|---:|
| 806 | 24 | 71 | 54 min 38 s | 32.41 s | 1.31482 |
| 369 | 24 | 71 | 53 min 43 s | 32.36 s | 0.00589 |

These are two measurements from one run. The first interval starts at client launch and includes evaluation-key setup and transfer over a local pipe. The second starts at the first reply. Across 12 observed blocks during the second reply, median weight loading and preparation took 12.26 seconds, and median encrypted evaluation took 122.33 seconds. The run used a degree-65,536 profile with 14 residual primes and channel normalization fitted to this checkpoint.

### Tuned bootstrap parameter estimate

The tuned profile has an extended bootstrap modulus of `log₂(QP) = 1407.000368` at ring degree 65,536. The table for sparse ternary secrets puts its 128-bit target at `log₂(QP) = 1436` for Hamming weight 192. The tuned residual and encapsulation modulus products also fall below their published limits at their respective secret weights. [Pinned parameter table](https://raw.githubusercontent.com/jdumezy/rlwe-params/2eb0e137e2874b03167956eeeb32d34632be41fe/tables/128bits_security.md)

The rotated primal Meet-LWE model estimated 130.39 bits of attack cost for the tuned bootstrap modulus. As a control, the same code reproduced the published 128.04629-bit estimate at the table boundary. This calculation covers one attack model and one evaluation-key exposure. Independent cryptographic and protocol review remain open. Use public inputs with this profile. [Pinned numerical model](https://github.com/jdumezy/rlwe-params/blob/2eb0e137e2874b03167956eeeb32d34632be41fe/rlwe_params/adapters/_exact.py)

#### Reproduce the modulus check

Run the check with the executable built for the profile you want to inspect. For the tuned profile, use the executable built with the scale-aligned patch.

```bash
git clone https://github.com/jdumezy/rlwe-params.git rlwe-params
git -C rlwe-params checkout --detach 2eb0e137e2874b03167956eeeb32d34632be41fe
ckks/radeon-ckks -parameters > parameters.json
python3 results/check-ckks-security.py parameters.json rlwe-params > modulus-check.json
```

The checker verifies the pinned tables against their raw estimator records and multiplies the exact primes. It reports whether each product meets the published bound and emits the arguments for estimating that product. Both checked builds report the 32,768-degree bootstrap modulus above the bound. The residual, bootstrap, and encapsulation products for the 65,536-degree profiles fall within their respective bounds.

To estimate the 65,536-degree bootstrap modulus directly, install the pinned estimator and its backends following the upstream instructions. Then pass the arguments from `modulus-check.json`.

```bash
mapfile -t estimator_args < <(jq -r '.checks[] | select(.log_n == 16 and .exposure == "bootstrap").estimator_args[]' modulus-check.json)
rlwe-params estimate "${estimator_args[@]}"
```

The comparison uses Lattigo's reported error standard deviation of 3.2 and the table's unlimited-sample model. Lattigo bounds its sampler. An attack-cost estimate covers the modeled lattice problem. Private-prompt use also depends on what the evaluator can observe after the client decrypts a reply. [Default noise parameters](https://github.com/tuneinsight/lattigo/blob/v6.2.0/core/rlwe/security.go) · [Lattigo security model](https://github.com/tuneinsight/lattigo/blob/v6.2.0/SECURITY.md)

### Separate evaluator process

The generation client ran a launcher that started a separately built evaluator on the Radeon host. The launcher received zero command-line arguments. Across two requests and two trained blocks, the evaluator retained encrypted recurrent state and all 2,048 decrypted output values matched the reference. The maximum absolute errors were 1.48 × 10⁻⁵ and 1.40 × 10⁻⁵. Both processes ran on the same host.

The CLI rejected five invalid configurations. The checks covered passing both a launcher and model paths, omitting both, and passing a launcher to split verification, evaluator mode, or the parameter report. [Evaluator setup](../README.md#run-the-evaluator-on-another-machine)

### Session startup bytes

The client process recorded 11,262,953,013 bytes written before its first reply. The binary format accounts for 4,907,425,622 bytes of residual evaluation keys, 6,340,846,773 bytes of refresh keys, one 14,680,590-byte ciphertext, and a 12-byte request header. This accounts for all but 16 process bytes. After the first reply, the change in the client write counter matched a single encrypted embedding plus the client-side JSON reply.

Lattigo's seeded key format can reconstruct one polynomial from a pseudorandom seed. A synthetic degree-1,024 check serialized and expanded one rotation key and one relinearization key. The key set used 164,254 bytes in seeded form and 328,254 bytes in full form. After expansion, the rotation and rescaled square matched all 512 expected values each, with maximum absolute error below 2.8 × 10⁻⁸.

### Smaller residual rotation keys

The evaluator uses 52 rotation keys exclusively in projections at CKKS level 10 or below. Generating them at level 10 leaves the 12 rotation keys used by normalization and conjugation at the full level. With the 14-prime profile, the serialized residual key set shrank from 4,907,425,622 bytes to 3,435,199,958 bytes. The two-request check on the RX 5700 XT passed all 2,048 hidden-value comparisons across the first two trained blocks. The largest absolute errors were 1.51 × 10⁻⁵ and 1.40 × 10⁻⁵.

Apply the [rotation-key patch](pruned-residual-keys.patch) after the [scale-aligned profile patch](scale-aligned-14-prime.patch). The check uses the same tuned checkpoint and normalization fits as the full run. Adjust the export paths in the command if you used different directories.

```bash
git apply --check results/pruned-residual-keys.patch
git apply results/pruned-residual-keys.patch
reference="$PWD/pretrained/work/candidate-reference"
model="$PWD/pretrained/work/candidate-model"
python pretrained/fit_variance_normalization.py --fixtures "$reference" \
  > "$reference/variance-fits.json"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  RADEON_TEST_GPU='RX 5700 XT' RADEON_BLOCK_LOG_N=16 \
  RADEON_VARIANCE_BIAS_FITS="$reference/variance-fits.json" \
  RADEON_FIRST_FIXTURE="$reference/pbd430a-block.bin" \
  RADEON_FINAL_FIXTURE="$reference/pbd430a-block-01.bin" \
  RADEON_FIRST_MODEL="$model/pbd430a-block.bin" \
  RADEON_FINAL_MODEL="$model/pbd430a-block-01.bin" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -run '^TestSplitSessionCarriesState$' .
```

### Seeded session startup

A two-request session on the RX 5700 XT sent 5,721,140,373 bytes over a local pipe for one starting token, including the seeded rotation and relinearization keys, the refresh encapsulation keys, and the encrypted embedding. The corresponding full-format request accounts for 11,262,952,997 bytes in the original full-model run. Seeded serialization reduced request size by 49.2%.

The evaluator spent 31.124 seconds expanding the residual and refresh keys before evaluating the first encrypted embedding. Across the two replies and the first two trained blocks, all 2,048 hidden values matched the reference within the specified tolerance. Maximum absolute error was 1.43 × 10⁻⁵ for the first reply and 1.41 × 10⁻⁵ for the second. A separate 24-block run also used this seeded format. [Full Radeon run](#full-tuned-generation-with-radeon-key-switching)

Apply the [seeded-session patch](seeded-session.patch) to a fresh checkout with the scale-aligned profile applied. Test each key variant in its own checkout.

```bash
git apply --check results/seeded-session.patch
git apply results/seeded-session.patch
export RADEON_SEEDED_SESSION=1
```

In the same shell, run the two-request check under [Smaller residual rotation keys](#smaller-residual-rotation-keys), starting at the `reference=` assignment. The environment variable also enables seeded startup for `-generate` when the client and evaluator both use the seeded-session patch.

### Trimmed seeded session startup

The trimmed format generates 52 projection rotation keys and seven bootstrap decoding rotation keys at the levels where they are used. The bootstrap relinearization key uses level 22. The evaluator checks the expected key levels and shapes before expansion.

The RX 5700 XT two-request test sent 4,626,932,477 bytes for one starting token, 19.1% fewer than the full-level seeded request. Both replies matched all 2,048 hidden values. Maximum absolute error was 1.47 × 10⁻⁵ for the first reply and 1.39 × 10⁻⁵ for the second. The evaluator ran all 360 expected Radeon key-switch products. The device was active in all 1,622 power samples. The test covers startup traffic over a local pipe and two trained blocks.

Apply the [trimmed seeded-session patch](trimmed-seeded-session.patch) after the [Radeon refresh patch](radeon-refresh.patch). Use the same build on both sides of the encrypted session.

```bash
git apply --check results/trimmed-seeded-session.patch
git apply results/trimmed-seeded-session.patch
export RADEON_SEEDED_SESSION=trimmed RADEON_GPU_REFRESH=1
```

Run the two-request check under [Smaller residual rotation keys](#smaller-residual-rotation-keys), starting at the `reference=` assignment.

### Radeon key switching in tuned generation

The evaluator used two CPU workers for decomposition and the RX 5700 XT for 360 key-switch products across 10 refreshes. The two replies matched all 2,048 reference values across the first two trained blocks. Maximum absolute error was 1.40 × 10⁻⁵ on the first reply and 1.37 × 10⁻⁵ on the second. The Radeon was active at every one of 2,235 power-state samples.

The session took 557.27 seconds including setup, and the 10 refreshes accounted for 197.60 seconds. In an earlier trial with CPU refreshes, the same two-request check took 619.25 seconds, with 210.50 seconds in refreshes. These are separate trials.

Apply the [Radeon refresh patch](radeon-refresh.patch) after the scale-aligned and seeded-session patches. Use `RADEON_GPU_REFRESH=1` on the evaluator to enable Radeon key switching. The two-request check inherits this setting when it starts the evaluator.

```bash
git apply --check results/radeon-refresh.patch
git apply results/radeon-refresh.patch
export RADEON_GPU_REFRESH=1 RADEON_SEEDED_SESSION=1
```

For the awake comparison, build the [OpenCL heartbeat](radeon-heartbeat.c) with the same OpenCL headers and library as the evaluator. Run it in the foreground in a separate terminal. It verifies a GPU result every two seconds for up to 24 minutes. Run the two-request check after the first tick prints, then stop the heartbeat.

```bash
cc -std=c11 -O2 -Ickks -Ickks/include results/radeon-heartbeat.c ckks/opencl.c \
  -lOpenCL -o radeon-heartbeat
RUSTICL_ENABLE=radeonsi ./radeon-heartbeat 'RX 5700 XT'
```

### Full tuned generation with Radeon key switching

The evaluator completed two encrypted replies through all 24 trained blocks on the RX 5700 XT. The client decrypted each reply and selected tokens 806 and 369, which match the native model. The same evaluator carried encrypted recurrent state between requests. All 5,112 recorded refresh key-switch products used the Radeon with two CPU decomposition workers.

| Reply | Encrypted blocks | Refreshes | Wall time | Sampled Radeon compute | Greedy logit margin |
|---|---:|---:|---:|---:|---:|
| 806 | 24 | 71 | 49 min 00 s | 44.41 s | 1.31478 |
| 369 | 24 | 71 | 47 min 54 s | 44.45 s | 0.00584 |

These intervals come from one run. The first includes key generation, transfer over a local pipe, and key expansion. The second begins at the first reply. The seeded request sent 5,721,140,373 bytes. The device was active at all 5,814 power-state samples. Refresh accounted for approximately 55% of recorded block evaluation time across both replies.

The earlier full run used CPU refresh and unseeded keys. The Radeon run also used the heartbeat. A matched comparison would be needed to isolate the effect of Radeon key switching. [Verified run measurements](tuned-radeon-full.json) · [Reproduction commands](#reproduce-full-tuned-generation-with-radeon-key-switching)

### Time-mix depth screen

The time-mix readout is linear in the projected input and the carried scan. Folding its public coefficients together removes one rescale from the readout path. Evaluating the cubic as a sum of a linear term and a quadratic times a linear term removes another level from the critical path. Across both trained fixture sequences and all 24 blocks, these rewrites matched 147,456 gate values within 2.09 × 10⁻¹⁷ in float64. Folding the token shift into a complex input projection matched 432 sampled rows within 4.45 × 10⁻¹⁶.

The level model covers 32 tokens across all 24 blocks. It counts only refreshes of the normalized time-mix input and the carried scan. The limb count sums the active input-projection primes over those tokens and blocks. [Screening script](screen-time-mix-depth.py)

| Variant | Modeled time-mix refreshes | Input-projection limb steps |
|---|---:|---:|
| Current | 1,008 | 8,448 |
| Paired refresh | 768 | 8,448 |
| Paired refresh with fused readout and balanced cubic | 768 | 6,912 |
| Also fold the token shift | 763 | 5,376 |
| Also use time variance bias where it fits | 699 | 5,472 |

The fused readout and balanced cubic preserve the paired refresh schedule with nine active input-projection primes. The degree-65,536 ciphertext check for this rewrite is queued. The remaining variants are level models and scalar arithmetic checks. Encrypted error and wall time remain unmeasured.

Run the screen with the 24-block tuned export and the scale-aligned build described below.

```bash
ckks/radeon-ckks -parameters > tuned-parameters.json
reference=pretrained/work/candidate-reference
model=pretrained/work/candidate-model
python pretrained/fit_variance_normalization.py --fixtures "$reference" > time-mix-fits.json
python3 results/screen-time-mix-depth.py "$reference" "$model" time-mix-fits.json tuned-parameters.json
```

### Four-token recurrent scan

The windowed scan keeps an encrypted checkpoint and up to three recent projections between replies. It applies the trained decay weights to the saved checkpoint and projections. A single rescale produces the readout, and every fourth step saves a new checkpoint.

At ring degree 65,536, the RX 5700 XT ran refresh key switching for two 32-step replays. Each replay used six projected inputs from a trained block. The token-by-token scan refreshed ten times per block. The four-token scan refreshed once, at step 17. The Radeon ran 792 key-switch products across both schedules, and all 418 sampled power states were active.

The windowed scan passed 65,536 readout and 16,384 checkpoint value comparisons. The maximum absolute errors were 3.49 × 10⁻⁷ for the readout and 9.18 × 10⁻⁷ for the checkpoints. This run covers the encrypted scan and linear readout. Full encrypted token latency with the window remains unmeasured.

Apply the [windowed-scan test patch](windowed-scan.patch) after the scale-aligned, seeded-session, and Radeon refresh patches. Use the first two reference fixtures from the tuned checkpoint. Start the heartbeat before running the test.

```bash
git apply --check results/windowed-scan.patch
git apply results/windowed-scan.patch
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  RADEON_TEST_GPU='RX 5700 XT' \
  SCAN_TUNED_FIXTURES="$PWD/pretrained/work/candidate-reference" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -run '^TestRadeonWindowedScan$' .
```

### Five-reply windowed session

The RX 5700 XT ran two sessions through the first two trained blocks at ring degree 65,536. Both schedules matched all 5,120 decrypted output values. The windowed schedule saved both scan checkpoints at the fourth reply and used them at the fifth. The comparison used one session per schedule.

| Schedule | Refreshes over five replies | Radeon key-switch products | Largest reply error |
|---|---:|---:|---:|
| Streaming | 27 | 972 | 2.83 × 10⁻⁵ |
| Four-token window | 25 | 900 | 3.60 × 10⁻⁵ |

The fourth reply accounted for both saved refreshes. All 2,573 sampled power states were active. [Verified session results](windowed-session.json)

To reproduce the sessions, apply the scale-aligned, seeded-session, and Radeon refresh patches in a separate checkout. Then apply the [windowed-session patch](windowed-session.patch) and export five reference tokens for each prompt.

```bash
git apply --check results/windowed-session.patch
git apply results/windowed-session.patch
reference="$PWD/pretrained/work/windowed-reference"
model="$PWD/pretrained/work/windowed-model"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python pretrained/export_block.py \
  --candidate pretrained/work/candidate --layers 24 --steps 5 \
  --out "$reference/pbd430a-block.bin" --model-dir "$model"
python pretrained/fit_variance_normalization.py --fixtures "$reference" \
  > "$reference/variance-fits.json"
```

Start the [long heartbeat](#reproduce-full-tuned-generation-with-radeon-key-switching) in a separate terminal. In the following command, set `power` to the Radeon device's runtime status file. Use the same OpenCL loader for both sessions.

```bash
(
  set -e
  mkdir -p run
  power=/sys/class/drm/card0/device/power/runtime_status
  while [ -r "$power" ]; do
    printf '%s %s\n' "$(date +%s)" "$(<"$power")"
    sleep 1
  done > run/power-samples.tsv &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT

  export RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB
  export RADEON_TEST_GPU='RX 5700 XT' RADEON_BLOCK_LOG_N=16 RADEON_TEST_FIVE_REPLIES=1
  export RADEON_SEEDED_SESSION=1 RADEON_GPU_REFRESH=1
  export RADEON_VARIANCE_BIAS_FITS="$reference/variance-fits.json"
  export RADEON_FIRST_FIXTURE="$reference/pbd430a-block.bin"
  export RADEON_FINAL_FIXTURE="$reference/pbd430a-block-01.bin"
  export RADEON_FIRST_MODEL="$model/pbd430a-block.bin"
  export RADEON_FINAL_MODEL="$model/pbd430a-block-01.bin"
  RADEON_SCAN_WINDOW=4 go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 1920s \
    -run '^TestSplitSessionCarriesState$' . > run/windowed.log 2>&1
  RADEON_SCAN_WINDOW='' go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 1920s \
    -run '^TestSplitSessionCarriesState$' . > run/streaming.log 2>&1
)
python3 results/verify-windowed-session.py run
```

### Compact time-mix branch

The compact branch folds the previous token's contribution into a complex input projection. The four-token scan and two-level cubic gate then leave enough levels for the output projection. Both normalization paths deliver the canonical CKKS scale at level 6.

The RX 5700 XT evaluated both projections for two three-token sequences in each of trained blocks 0 and 18. The first block used a variance-bias fit. The second used its original normalization polynomial. The test started each input at level 13 and completed the time residual without a refresh between normalization and projection.

All 12,288 normalization values and 12,288 time residual values passed. The largest absolute errors were 3.41 × 10⁻⁵ and 6.69 × 10⁻⁶, respectively. Level analysis identifies 21 eligible blocks in the tuned checkpoint. The other three retain the existing time-mix circuit. [Full-model results](#full-tuned-generation-with-compact-time-mixing)

Apply the [compact time-mix test patch](compact-time-branch.patch) in a separate checkout after the scale-aligned, seeded-session, and Radeon refresh patches. Use the tuned reference fixtures and their normalization fits.

```bash
git apply --check results/compact-time-branch.patch
git apply results/compact-time-branch.patch
reference="$PWD/pretrained/work/candidate-reference"
python pretrained/fit_variance_normalization.py --fixtures "$reference" \
  > "$reference/variance-fits.json"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  RADEON_TEST_GPU='RX 5700 XT' COMPACT_TIME_FIXTURES="$reference" \
  COMPACT_TIME_FITS="$reference/variance-fits.json" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -run '^TestRadeonCompactTrainedTimeBranch$' .
```

### Retain a normalization level in blocks 4 through 6

The compact time-mix path needs level 6 after normalization. The fitted variance polynomials for blocks 4, 5, and 6 missed the calibration tolerance. The revised path maps the sum of squares onto the Chebyshev interval by adjusting the ciphertext scale and adding a plaintext bias. It evaluates the checkpoint export's original degree-31 polynomial and saves the rescale in the variance mapping.

On the RX 5700 XT at degree 65,536, the three revised time branches passed 18,432 normalization checks and 18,432 time residual checks. The largest absolute errors were 3.42 × 10⁻⁵ and 8.71 × 10⁻⁸, respectively. All 18 positions left normalization at level 6 and completed the recurrent scan and time residual without another refresh.

A separate evaluator processed two requests through blocks 4, 5, and 6 in sequence and carried the encrypted recurrent state into the second reply. The client verified all 2,048 output values, with a maximum absolute error of 1.11 × 10⁻⁶. Each reply used five refreshes across the three blocks. [Radeon measurements](exact-time-normalization.json)

Apply the [exact normalization patch](exact-time-normalization.patch) after the six patches in the compact-generation recipe below. Use the same checkpoint and normalization fits.

```bash
reference="$PWD/pretrained/work/candidate-reference"
python pretrained/fit_variance_normalization.py --fixtures "$reference" > "$reference/variance-fits.json"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  RADEON_TEST_GPU='RX 5700 XT' COMPACT_TIME_FIXTURES="$reference" \
  COMPACT_TIME_FITS="$reference/variance-fits.json" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 9m \
  -run '^TestRadeonExactTimeNormalizationBranch$' .
```

To run the three-block session, select the fit rows for blocks 4 through 6 and renumber them for the shorter evaluator. Pass the original block files to the client test.

```bash
model="$PWD/pretrained/work/candidate-model"
jq '[.[] | select(.block >= 4 and .block <= 6) | .block -= 4]' \
  "$reference/variance-fits.json" > time-fits-04-06.json
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  RADEON_TEST_GPU='RX 5700 XT' RADEON_BLOCK_LOG_N=16 RADEON_GPU_REFRESH=1 \
  RADEON_SEEDED_SESSION=trimmed RADEON_COMPACT_TIME_BRANCH=1 \
  RADEON_VARIANCE_BIAS_FITS="$PWD/time-fits-04-06.json" \
  RADEON_FIRST_FIXTURE="$reference/pbd430a-block-04.bin" \
  RADEON_MIDDLE_FIXTURE="$reference/pbd430a-block-05.bin" \
  RADEON_FINAL_FIXTURE="$reference/pbd430a-block-06.bin" \
  RADEON_FIRST_MODEL="$model/pbd430a-block-04.bin" \
  RADEON_MIDDLE_MODEL="$model/pbd430a-block-05.bin" \
  RADEON_FINAL_MODEL="$model/pbd430a-block-06.bin" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 14m30s \
  -run '^TestSplitSessionCarriesState$' .
```

The full checkpoint returned both expected token IDs, 806 and 369, on the RX 5700 XT. All 24 blocks used compact time mixing on both replies. The evaluator logged 3,384 Radeon key-switch products and a 4,626,932,477-byte seeded request. [Full normalization measurements](tuned-radeon-exact-time.json)

| Reply | Refreshes | Wall time | Sum of refresh time |
|---|---:|---:|---:|
| 806 | 47 | 27 min 19 s | 13 min 05 s |
| 369 | 47 | 25 min 58 s | 13 min 04 s |

The first interval includes evaluation-key setup and transfer over a local pipe. The second begins when the client receives the first token. The earlier compact run used 50 refreshes per reply on the same tuned checkpoint. Each build ran once. [Earlier compact measurements](tuned-radeon-compact.json)

Use the compact generation command below with the exact normalization patch applied. Verify the resulting token and evaluator logs with `verify-full-radeon.py --exact-time`.

### Pack the four channel tiles into one ciphertext

The channel path temporarily uses 4,096 logical slots for the four 1,024-channel tiles. It evaluates the learned channel gate in those slots, then sums the readout contributions with two rotations. The result uses 1,024 slots and the residual's canonical scale.

On the RX 5700 XT at degree 65,536, five warm pairs compared both layouts on the same trained block-23 ciphertexts. Each pair used a different activation and the leading layout alternated. The timer covered the complete channel branch, including host rotations, transfers, the nonlinear gate, and the final reduction. The test excluded preparation and key setup. All 10,240 timed output values passed, with a maximum absolute error of 1.03 × 10⁻⁷. The Radeon was active at every recorded power sample. [Matched branch measurements](radeon-packed-channel.json)

| Channel layout | Median over five timed runs | Range | OpenCL groups per sample |
|---|---:|---:|---:|
| Separate tiles with shared output rotations | 16.645 s | 16.499–17.811 s | 256 |
| Four tiles in one ciphertext | 6.650 s | 5.783–6.953 s | 64 |

A separate evaluator used packed channels in two encrypted replies through checkpoint blocks 3 and 4. The client checked all 2,048 output values, with a maximum absolute error of 1.05 × 10⁻⁶. The extra seeded rotation key added 3,145,880 bytes to the request. This session used the earlier compact time-mix schedule. [Split-session measurements](radeon-packed-channel.json)

A second split test combined packed channels with the revised normalization in blocks 4 through 6. The evaluator carried encrypted recurrent state across both requests and ran 384 packed OpenCL groups. The client verified all 2,048 output values, with a maximum absolute error of 1.51 × 10⁻⁶. Each request used five refreshes across the three blocks. [Combined split measurements](radeon-packed-channel.json)

Apply the [packed-channel patch](packed-channel-layout.patch) after the six patches in the compact-generation recipe below. Use the same OpenCL loader and heartbeat.

```bash
reference="$PWD/pretrained/work/candidate-reference"
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=12GiB \
  RADEON_TEST_GPU='RX 5700 XT' PACKING_FIXTURE="$reference/pbd430a-block-23.bin" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 1050s \
  -run '^TestRadeonFourPackedChannelTiles$' .
```

In the split client, select the packed channel circuit with `RADEON_SEEDED_SESSION=packed` and `-block-log-n 16`. To reproduce the combined split test, apply the exact normalization patch before the packed-channel patch and set `RADEON_SEEDED_SESSION=packed` in the three-block command above.

The RX 5700 XT returned native token IDs 806 and 369 with packed channels and exact time normalization through all 24 blocks. The verifier counted 47 refreshes per reply, 3,072 packed OpenCL groups, and 3,384 Radeon key-switch products across the session. The client sent 4,630,078,357 seeded startup bytes, including 3,145,880 bytes for the extra rotation key. [Full packed measurements](tuned-radeon-packed-channel.json)

| Reply | Separate channel tiles | Packed channel tiles | Wall time reduction |
|---|---:|---:|---:|
| First, including setup | 27 min 19 s | 22 min 30 s | 17.6% |
| Second, timed from the first reply | 25 min 58 s | 20 min 31 s | 21.0% |

Each layout ran once with the same hardware, checkpoint, public prompt, and exact time normalization. Refreshes took 12 min 14 s of the second packed reply. [Separate-tile measurements](tuned-radeon-exact-time.json)

For the full-model run, apply the [exact normalization patch](exact-time-normalization.patch) and then the packed-channel patch after the six compact-generation patches and before building. Use the same two-reply command with `RADEON_SEEDED_SESSION=packed` in place of `trimmed`. Verify the token and evaluator logs with both profile flags.

```bash
python3 "$patches/verify-full-radeon.py" --exact-time --packed-channel \
  tuned-radeon-tokens.jsonl tuned-radeon-evaluator.log
```

#### Profile ciphertext refreshes

A profiled split evaluator ran blocks 4 and 5 across two encrypted replies. It performed six refreshes and used the Radeon for all 216 transform key-switch products. The client verified all 2,048 output values, with a maximum absolute error of 9.07 × 10⁻⁷. The coefficient and slot transforms accounted for 53.68 of the 88.70 sampled CPU seconds on the bootstrap caller. Modular reduction accounted for 19.89 seconds and the modulus raise accounted for 15.13 seconds. The labeled interval includes 98.70 sampled CPU seconds across the caller and its workers. These are CPU profile samples from one two-block diagnostic. [Profile measurements](radeon-packed-refresh-profile.json)

Apply the [profile patch](packed-refresh-profile.patch) after the full packed patch stack and rebuild. Run `TestSplitSessionCarriesState` with the block-4 and block-5 reference fixtures as the first and final fixtures. Renumber the normalization fit rows for those two blocks from zero and pass them through `RADEON_VARIANCE_BIAS_FITS`. Keep `RADEON_SEEDED_SESSION=packed`, `RADEON_GPU_REFRESH=1`, `RADEON_COMPACT_TIME_BRANCH=1`, and `RADEON_BLOCK_LOG_N=16`. Use `RADEON_EVALUATOR_LAUNCHER` to start the evaluator below, with the same OpenCL loader and heartbeat as the full run. Set `binary` and `model` to the evaluator binary and weights-only directory.

```bash
exec "$binary" -evaluate -block-log-n 16 -gpu 'RX 5700 XT' \
  -cpuprofile radeon-refresh.pprof \
  -model "$model/pbd430a-block-04.bin" -model "$model/pbd430a-block-05.bin"
```

After the session exits, inspect the bootstrap samples with `go tool pprof -top -cum -tagfocus='phase=bootstrap' radeon-refresh.pprof`.

#### Screen modulus conversion and projection arithmetic

Lattigo's `ModDownQPtoQNTT` converts key-switch results from the extended modulus back to the ciphertext modulus. An isolated CPU benchmark used the degree-65,536 modulus chains from the tuned evaluator. It compared Lattigo v6.2.0 with a serial scratch-reuse variant and a two-worker variant. The workers split the forward and inverse transforms by prime. All three used the same basis extension between those transforms. The run warmed the three arms once, then timed six groups of eight inputs per shape and rotated the arm order. Both variants agreed with Lattigo on every checked output residue. [Raw pairs and primes](radeon-arithmetic-screen.json)

| Shape | Stock median | Serial scratch reuse | Two workers | Paired median reduction with two workers |
|---|---:|---:|---:|---:|
| Residual level 6 | 14.29 ms | 14.06 ms | 9.73 ms | 32.6% |
| Residual level 10 | 21.18 ms | 21.18 ms | 13.04 ms | 35.1% |
| Bootstrap level 18 | 31.96 ms | 31.30 ms | 24.85 ms | 27.8% |
| Bootstrap level 24 | 41.59 ms | 42.89 ms | 29.39 ms | 30.0% |

The two-worker variant finished sooner in all six timed groups for each shape. These timings cover one polynomial at a time.

A three-block split session measured the same operation inside encrypted generation. The test binary selected the stock or two-worker routine at launch. Both runs processed trained blocks 4 through 6, carried encrypted recurrent state across two replies, and passed all 2,048 output comparisons. The maximum absolute error was 1.28 × 10⁻⁶ for stock and 1.42 × 10⁻⁶ for two workers. Each run recorded 2,640 eligible conversions, 288 Radeon refresh key switches, and 384 OpenCL projection groups. [Split-session measurements](radeon-basis-live.json)

| Interval | Stock | Two workers |
|---|---:|---:|
| First reply, block evaluation | 114.638 s | 122.289 s |
| Follow-up, block evaluation | 116.620 s | 105.990 s |
| Follow-up, just refresh | 65.300 s | 60.815 s |
| Complete session test, including setup | 324.640 s | 350.600 s |

The two-worker session ran first. Its follow-up block evaluation was 9.1% shorter, and the complete session test was 8.0% longer. These observations come from one session per version. Repeat the warm comparison before selecting the two-worker routine for a full-model benchmark.

A separate RX 5700 XT test measured a synthetic projection group at degree 65,536 with seven 30-bit primes and 32 baby rotations. Both kernels used the same 64-bit buffers and transfer sizes. The warm median fell from 4.777 ms with 64-bit arithmetic to 2.492 ms with 32-bit arithmetic. The ranges were 4.383 to 4.834 ms and 2.320 to 2.660 ms across six alternating pairs. Every result agreed with an independent modular dot product. The screen covers a 30-bit projection group. The tuned decoder uses a different modulus chain. [OpenCL measurements](radeon-arithmetic-screen.json)

#### Move forward transforms to the Radeon during decomposition

Digit decomposition prepares the RNS polynomials for a key-switch product. Both benchmark arms used two CPU workers for inverse transforms and basis extension. The offload arm ran the forward transforms on the RX 5700 XT with host staging, transfer, and readback inside the timer. The benchmark used the tuned degree-65,536 bootstrap primes and the same synthetic polynomial in each pair. The two paths agreed on all 116,981,760 checked residues, including the warmups. [Raw decomposition measurements](radeon-decompose-ntt.json)

| Bootstrap shape | CPU median and range | Radeon forward transforms median and range | Offload wins |
|---|---:|---:|---:|
| 19 ciphertext primes, six auxiliary primes | 60.58 ms, 59.39–61.90 ms | 61.88 ms, 61.51–62.77 ms | 1 of 6 |
| 25 ciphertext primes, six auxiliary primes | 121.85 ms, 110.10–163.16 ms | 98.01 ms, 94.92–131.33 ms | 5 of 6 |

The paired median reduction at the larger shape was 16.7%. The Radeon ran 130 forward transforms per input at that shape, with 130 MiB of coefficient rows written and read in total. These timings cover decomposition, before key-switch multiplication.

A complete refresh test offloaded forward transforms for just the 25-prime shape. Each pair used the same encrypted checkpoint activation and the same evaluation keys. Both versions ran 36 Radeon key-switch products per refresh. The candidate offloaded the forward transforms for seven of those products. Across six timed pairs, all 11,010,048 checked output residues matched. The largest decrypted error was 1.18 × 10⁻⁶ across 12,288 checked values. [Complete refresh measurements](radeon-selective-ntt.json)

| Complete refresh path | Median | Range |
|---|---:|---:|
| Two CPU workers for decomposition | 15.683 s | 15.133–16.805 s |
| Radeon forward transforms at the larger shape | 15.991 s | 14.829–17.301 s |

Selective offload shortened decomposition in five pairs and shortened the complete refresh in two. The timed candidate read the transformed digits back to the host before the key-switch path uploaded them again. These measurements give no repeatable complete-refresh gain for the staged offload path.

#### Keep the transformed digits in GPU memory

The resident path uploads each digit buffer once. It runs the forward number-theoretic transforms and the key-switch multiplication on the same OpenCL queue, using the same buffer. The staged path transfers the transformed rows back to the host before uploading the complete digit buffer. The resident path avoids 130 MiB of OpenCL reads and writes per stock product and 165 MiB per factored product. All three paths still upload the evaluation key and read back the product. [Measurements and transfer counts](radeon-resident-gadget-forward.json)

The RX 5700 XT benchmark used one Galois key per degree-65,536 layout and six matched synthetic RNS inputs after one warm-up. It rotated the order of the three paths. The timer covered decomposition, packing, transfers, and the complete gadget product. All 173,408,256 checked output residues matched the CPU reference, including the warm-up.

| Bootstrap layout | CPU forward transforms | Staged GPU forward transforms | Resident GPU forward transforms |
|---|---:|---:|---:|
| Stock, 25 Q primes and 6 P primes | 183.89 ms | 180.11 ms | 121.32 ms |
| Factored, 27 Q primes and 5 P primes | 224.23 ms | 222.67 ms | 154.81 ms |

The resident path finished sooner than both controls in all six timed rounds at each shape. Its paired median reduction against the CPU path was 34.4% for stock and 31.5% for factored. Resident timings ranged from 118.81 to 133.15 ms for stock and 140.72 to 176.84 ms for factored. These timings cover one gadget product. The complete refresh also performs modulus conversion and other operations.

Apply the [shared-buffer patch](radeon-resident-gadget-forward.patch) after the [factored refresh patch](radeon-factored-state.patch) on the full adapted evaluator. Use the same OpenCL loader and start the [Radeon heartbeat](#radeon-key-switching-in-tuned-generation). Run the matched test.

```bash
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=6GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_RESIDENT_FORWARD_REPORT="$PWD/resident-forward.json" \
	go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 4m \
	-run '^TestRadeonResidentGadgetForward$' .
```

#### Time the shared buffer inside a complete refresh

The factored layout used the shared buffer for three of its 22 Radeon key-switch products. The control used two CPU workers for all forward transforms and ran the same 22 key-switch products on the Radeon. Each pair used the same encrypted activation and evaluation keys. The test cycled through three activations from trained block 4 and alternated the leading path. Key setup and client checks ran outside the timer. [Paired refresh measurements](radeon-resident-refresh.json)

| Complete refresh path | Median of six timed runs | Range |
|---|---:|---:|
| Two CPU workers for forward transforms | 15.613 s | 14.114–15.900 s |
| GPU forward transforms with a shared digit buffer | 15.318 s | 13.571–16.183 s |

The shared-buffer path finished sooner in four pairs. Its paired median reduction was 1.89%. The experiment required five of six wins and a reduction of at least 2% before testing the candidate in the split decoder. The complete-refresh result missed that threshold, so the decoder retains the existing CPU transform path. All 11,010,048 timed output residues matched between the paths. The largest decrypted error was 2.79 × 10⁻⁶ across 12,288 timed values.

Apply the [complete-refresh test patch](radeon-resident-refresh-test.patch) after the shared-buffer patch. Use the same trained block-4 fixture, OpenCL setup, and heartbeat as the [factored refresh comparison](#factor-the-tuned-refresh-transforms).

```bash
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=17GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_DFT_FIXTURE="$reference/pbd430a-block-04.bin" \
	RADEON_RESIDENT_REFRESH_REPORT="$PWD/resident-refresh.json" \
	go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 9m \
	-run '^TestRadeonResidentForwardRefresh$' .
```

#### Factor the tuned refresh transforms

The factored layout reduced the two transforms from 253 to 107 total diagonals and from 36 to 22 measured Radeon key-switch products per refresh. The tuned residual parameters stayed fixed at degree 65,536 with 14 modulus primes. Five 56-bit auxiliary primes kept the candidate's bootstrap modulus below the stock layout's value. An earlier run with seven 40-bit auxiliary primes failed the first decrypted comparison. [Matched measurements and rejected trial](radeon-tuned-refresh-layout.json)

| Layout | Median complete refresh | Range | Radeon products per refresh |
|---|---:|---:|---:|
| Stock | 19.346 s | 19.088–21.135 s | 36 |
| Factored | 18.352 s | 18.018–18.672 s | 22 |

The factored layout finished sooner in all five timed pairs. The median paired reduction was 5.6%. Each pair used the same encrypted checkpoint activation and alternated the leading layout. One earlier pair warmed both evaluators. Across all six pairs, the client verified 12,288 decrypted values, with a maximum absolute error of 2.68 × 10⁻⁶. The timing includes key switches, transfers, and computation inside the refresh. Setup and the client checks ran outside the timer.

A split session evaluated trained blocks 4 through 6 with the factored layout and carried encrypted recurrent state across both replies. The client verified all 2,048 output values, with a maximum absolute error of 1.86 × 10⁻⁶. Each reply used four refreshes. The two replies ran 176 Radeon key-switch products and 384 OpenCL projection groups. The request sent 4.563 GB at startup. The measured session covers this three-block slice. [Encrypted state verification](radeon-factored-state.json)

The factored evaluator reported an extended bootstrap modulus of `log₂(QP) = 1406.001776` at ring degree 65,536. The exact residual, bootstrap, and encapsulation modulus products fall below the pinned published limits for their respective secret weights. The bootstrap limit is 1,436 modulus bits for a weight-192 secret. The check compares modulus products against published parameter bounds. Independent cryptographic and protocol review remain open. [Factored parameters and comparison](radeon-factored-moduli.json)

To reproduce the factored lookup, set `RADEON_TEST_FACTORED_BOOTSTRAP=1` when you run `radeon-ckks -parameters`. Select the 65,536-degree profile and use the pinned checker described in [Reproduce the modulus check](#reproduce-the-modulus-check).

For `TestSplitSessionCarriesState`, apply the [factored layout patch](radeon-factored-state.patch) to the packed evaluator and set `RADEON_TEST_FACTORED_BOOTSTRAP=1`. Use the degree-65,536 profile, packed seeded sessions, and compact time mixing. Pass the adapted model and reference files for blocks 4, 5, and 6. Renumber their six normalization fit rows from block zero before setting `RADEON_VARIANCE_BIAS_FITS`.

For a complete adapted-checkpoint trace with the same layout, pass `--factored-bootstrap` to [the full-run verifier](verify-full-radeon.py) along with `--exact-time`, `--packed-channel`, and the `--parallel-plan` generation oracle. The verifier checks the factored layout’s startup bytes and key-switch count in addition to the generated tokens and block schedule.

Apply the [benchmark patch](radeon-tuned-refresh-layout-benchmark.patch) after the full packed patch stack. Start the same Radeon heartbeat and use the trained block-4 reference fixture.

```bash
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=17GiB \
  RADEON_TEST_GPU='RX 5700 XT' RADEON_DFT_FIXTURE="$reference/pbd430a-block-04.bin" \
  RADEON_DFT_REPORT="$PWD/tuned-refresh-layout.json" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -timeout 8m \
  -run '^TestRadeonTransformLayoutLatency$' .
```

#### Share input normalization across both model branches

In the adapted checkpoint, blocks 16 through 23 evaluate both branches from the same RMS-normalized block input. A ridge fit predicts the channel branch's original, post-time-mix normalized features from that shared input. The export folds the map and channel gains into the channel projections. The time branch keeps its original recurrence and folds its gain into the time projection. Both branches add their output to the same residual. [Quality, folding, and Radeon results](radeon-ssm-parallel-branches.json)

The initial 12-block candidate matched 89.6% of the sequential checkpoint's top next-token choices on 1,600 WikiText-2 test tokens, below the 90% gate. A second screen fitted maps on more training windows and ranked blocks on separate training windows. It selected eight blocks on validation. Across 2,560 disjoint test tokens, perplexity was 33.42 for the adapted checkpoint and 33.00 for the sequential checkpoint. The adapted model matched 2,434 of the sequential model's top choices and predicted 981 gold next tokens, compared with 984 for the sequential checkpoint. These are plaintext quality checks on fixed text windows. [WikiText-2 data](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

A split evaluator ran checkpoint blocks 15 through 17 on the RX 5700 XT. Blocks 16 and 17 shared input normalization and each used one refresh. Both replies used three refreshes total and the client checked all 2,048 output values against the adapted plaintext reference. Maximum absolute error was 1.27 × 10⁻⁶. The evaluator logged 216 Radeon key-switch products and 384 packed OpenCL groups across both requests. The two requests reused the same evaluator and carried encrypted recurrent state across the reply boundary. [Encrypted split-session measurements](radeon-ssm-parallel-branches.json)

A five-reply split test used the same three model files and five consecutive encrypted input embeddings. All three blocks saved their recurrence checkpoint at level 4 after the fourth reply. The fifth reply refreshed each checkpoint and used six refreshes in total. The first four replies used three refreshes each. The client verified all 5,120 output values, with maximum absolute error of 1.53 × 10⁻⁶. The evaluator logged 648 Radeon key-switch products and 960 packed OpenCL groups across the test. [Recurrent refresh measurements](radeon-ssm-parallel-branches.json)

Use the trained checkpoint from the instruction fine-tuning recipe, the pinned tokenizer, and the WikiText-2 raw train, validation, and test Parquet files. Set `checkpoint`, `wiki`, and `run` to their directories. Put the Tiny Shakespeare calibration corpus at `radeon/tinyshakespeare.txt`. Run the quality screen with NumPy, PyArrow, and Tokenizers, then export the tested three-block range.

```bash
PYTHONPATH="$PWD/pretrained" python results/screen_ssm_parallel_branches.py --more-calibration \
  --checkpoint "$checkpoint" --tokenizer pretrained/inputs/tokenizer.json \
  --train "$wiki/train.parquet" --validation "$wiki/validation.parquet" --test "$wiki/test.parquet" \
  --out "$run/quality.json" --maps "$run/maps.npz"
PYTHONPATH="$PWD/pretrained" python results/export_ssm_parallel_branches.py \
  --checkpoint "$checkpoint" --tokenizer pretrained/inputs/tokenizer.json --corpus radeon/tinyshakespeare.txt \
  --screen "$run/quality.json" --maps "$run/maps.npz" --out "$run/export" --first-block 15 --last-block 17
python pretrained/fit_variance_normalization.py --fixtures "$run/export/reference" \
  --first-block 15 --last-block 17 > "$run/fits.json"
```

Apply the [shared normalization patch](ssm-parallel-branches.patch) after the full packed patch stack. Use the three-block session command above with `RADEON_SEEDED_SESSION=packed`, the fit file from the export, and blocks 15 through 17 as the reference and weights-only models. The `RCW2` weights contain the folded projections and select the shared normalization circuit. The leading `RCW1` block uses sequential branches.

For the recurrent refresh check, export the same three blocks with `--fixture-steps 5`. Set `RADEON_TEST_FIVE_REPLIES=1` in the split test environment and pass `-timeout 16m` to `go test`.

#### Prefill two encrypted prompt positions before state renewal

The factored RX 5700 XT evaluator ran the same three trained blocks. One request supplied two encrypted prompt positions and returned one encrypted reply. The client then supplied three more encrypted inputs over the same connection. It verified all 4,096 returned hidden values against the adapted plaintext reference. The largest printed absolute error was 2.41 × 10⁻⁶. [Prefill and renewal measurements](radeon-prefill-renewal.json)

The evaluator saved a level-4 recurrent checkpoint per block at input position four. At position five it renewed all three checkpoints. Refresh counts were six for prefill, three for each of the next two replies, and six for the final reply. The evaluator recorded 396 Radeon key-switch products and 960 packed OpenCL groups. The complete test took 659.79 seconds, including key setup and client checks. These are measurements from one trained three-block slice.

Export the five-position fixtures for blocks 15 through 17 using the commands above. Apply the [factored refresh patch](radeon-factored-state.patch) and the [prefill test patch](radeon-prefill-renewal-test.patch) to the packed evaluator. In the split test environment, set `RADEON_TEST_FACTORED_BOOTSTRAP=1`, `RADEON_TEST_FIVE_REPLIES=1`, and `RADEON_TEST_PREFILL=2`. Write the verbose Go test output to `session.log` in the directory that holds the export manifest. Verify the trace with `python results/verify-radeon-prefill-renewal.py "$run/export"`.

#### Run the full adapted checkpoint

The RX 5700 XT evaluated all 24 blocks for each of two encrypted replies. Both replies matched the adapted plaintext reference and the earlier sequential checkpoint's token IDs 806 and 369. The evaluator logged shared normalization once in each of the eight adapted blocks per reply. It counted 39 refreshes per reply, 2,808 Radeon key-switch products, and 3,072 packed OpenCL groups across the session. The initial seeded request contained 4,630,078,357 bytes. [Full adapted measurements](tuned-radeon-shared-normalization.json)

| Reply | Sequential branches | Eight shared normalizations | Wall time reduction |
|---|---:|---:|---:|
| First, including setup | 22 min 30 s | 19 min 42 s | 12.4% |
| Second, timed from the first reply | 20 min 31 s | 18 min 44 s | 8.7% |

Each layout ran once on the same RX 5700 XT and public prompt. Both exports used the same base checkpoint. The adapted export changed the projections and normalization schedule in blocks 16 through 23. Refresh time in the second reply was 10 min 32 s. The device reported active in all 1,014 power samples after the keep-awake helper handoff. The launch shell reported an EOF error after the client and evaluator exited and the benchmark wrote its verified report. The standalone verifier checked both tokens, all block records, and the device operation counts from the saved logs. [Sequential packed measurements](tuned-radeon-packed-channel.json)

Run the export from the previous section with `--first-block 0 --last-block 23`. Write it to a new directory and set `adapted` to that directory's absolute path. The export writes `generation-oracle.json` from an independent plaintext computation with the original projections and fitted maps.

For a longer public run, pass `--generation-prompt` with a JSON array of 1 to 32 token IDs. Set `--generation-tokens` to the required number of replies. The default oracle uses one prompt token and two replies. The full-run verifier checks all prefill positions and the four-position recurrent checkpoints for the exact-time layout.

```bash
python pretrained/fit_variance_normalization.py --fixtures "$adapted/reference" > "$adapted/fits.json"
```

Apply the [shared normalization patch](ssm-parallel-branches.patch) after the full packed patch stack and rebuild `ckks/radeon-ckks`. Start the [long Radeon heartbeat](#reproduce-full-tuned-generation-with-radeon-key-switching). Use the same OpenCL loader for both processes.

```bash
set -euo pipefail
blocks=(-model "$adapted/model/pbd430a-block.bin")
for i in $(seq -w 1 23); do blocks+=(-model "$adapted/model/pbd430a-block-$i.bin"); done
replies=$(jq -er '.generated_token_ids | length' "$adapted/generation-oracle.json")

jq -c '.prompt_token_ids' "$adapted/generation-oracle.json" | \
	env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
	RADEON_SEEDED_SESSION=packed RADEON_GPU_REFRESH=1 RADEON_COMPACT_TIME_BRANCH=1 \
	RADEON_VARIANCE_BIAS_FITS="$adapted/fits.json" \
	ckks/radeon-ckks -block-log-n 16 -head "$adapted/reference/client-head.bin" \
	-generate "$replies" "${blocks[@]}" \
	> adapted-tokens.jsonl 2> adapted-evaluator.log

python "$patches/verify-full-radeon.py" --exact-time --packed-channel \
	--parallel-plan "$adapted/generation-oracle.json" adapted-tokens.jsonl adapted-evaluator.log
```

Measure the first wall interval from client launch through receipt of the first token. Measure each follow-up interval from the preceding reply. The first interval includes setup, seeded key transfer over the local pipe, and all prefill positions. The verifier counts each block's preparation once for that request.

#### Fit shared normalization on the adapted model's activations

Fit an affine map from the shared normalized input to the channel features. Add the projected offset to the polynomial coefficients during export so the evaluator runs the same shared-normalization circuit. The fit for each selected block uses activations produced by the preceding adapted blocks.

The validation sweep completed five layouts before its 20-minute limit. Both 12-block fits passed the preset validation thresholds. The completed 16- and 20-block fits missed them. Choose by block count and then validation loss. The replay command below reproduced the complete validation and test report and the fitted map archive byte for byte.

The test used 5,120 scored WikiText-2 tokens in fresh windows. Perplexity was 30.33 for the original checkpoint, 30.79 for the verified eight-block adaptation, and 31.11 for the 12-block adaptation. The 12-block model matched 4,731 of the original model's top choices. Its perplexity was 1.0% higher than the eight-block model's. [Quality and encrypted results](radeon-ssm-affine-normalization.json)

A separate evaluator ran checkpoint blocks 13 through 15 on the RX 5700 XT. Blocks 14 and 15 used the affine fits. The exporter reproduced the explicit affine calculation on the reference prompts within 2.43 × 10⁻¹⁷ absolute error. The encrypted session carried recurrent state through two requests and used three refreshes per request. All 2,048 checked output values agreed with the adapted plaintext reference within 1.77 × 10⁻⁶.

The evaluator validates both normalization records in each export. A shared block evaluates the time normalization once. If that interval cannot supply a valid fit for the unused channel record, the exporter calibrates the unused record on the post-time residual. This changed only block 5's unused record in the full 12-block export. The active normalization and packed weights matched the first export byte for byte. The plaintext continuation also matched the first export.

Use the same checkpoint, tokenizer, and WikiText files as the eight-block experiment. The measured replay used Python 3.12.13, NumPy 1.26.4, PyArrow 20.0.0, and Tokenizers 0.22.2. Set `previous_maps` to the eight-block experiment's fitted `maps.npz`. The replay checks the source file digests and sampled windows, then rebuilds the selected map. Omit `--validation-report` to repeat all five recorded validation layouts.

```bash
env PYTHONPATH="$PWD/pretrained" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
	python results/screen_ssm_affine_normalization.py \
	--checkpoint "$checkpoint" --tokenizer pretrained/inputs/tokenizer.json \
	--train "$wiki/train.parquet" --validation "$wiki/validation.parquet" --test "$wiki/test.parquet" \
	--previous results/radeon-ssm-parallel-branches.json --previous-maps "$previous_maps" \
	--validation-report results/radeon-ssm-affine-normalization.json \
	--out "$run/affine-quality.json" --maps "$run/affine-maps.npz"
```

Pass the affine quality report and maps to the [same exporter](#share-input-normalization-across-both-model-branches) with `--first-block 13 --last-block 15`. Pass that range to `pretrained/fit_variance_normalization.py` when fitting the exported reference fixtures. Use the same packed evaluator and split-session test with checkpoint blocks 13, 14, and 15.

#### Measure the full 12-block adaptation

The RX 5700 XT ran all 24 blocks and returned token IDs 806 and 369. Both matched the adapted plaintext reference and the eight-block control. Each reply used 35 ciphertext refreshes. The two requests ran 2,520 Radeon key-switch products and 3,072 OpenCL projection groups. The evaluator received evaluation keys and encrypted embeddings. The client retained the secret key and selected the next token locally. [Full-run measurements](tuned-radeon-affine-normalization-full.json)

| Reply | Eight shared blocks | Twelve shared blocks | Observed time reduction |
|---|---:|---:|---:|
| First, including setup | 19 min 42 s | 18 min 32 s | 5.9% |
| Follow-up | 18 min 44 s | 17 min 36 s | 6.1% |

Each layout ran once with the same evaluator binary, source checkpoint, prompt, and generated token history. Refresh time dropped by 57.6 seconds in the follow-up, which finished 68.4 seconds sooner in this run. The initial request still sent 4.63 GB. The Radeon reported active in all 1,085 recorded samples during the 12-block run. [Eight-block control](tuned-radeon-shared-normalization.json)

To reproduce the full run, export the affine model with `--first-block 0 --last-block 23`, fit the normalization records for all 24 blocks, and use the [full-generation command and verifier](#run-the-full-adapted-checkpoint). Pass the affine export's `generation-oracle.json` to `--parallel-plan`.

#### Test single-block extensions of the twelve-block layout

The archived calibration applied affine maps twice in earlier shared blocks. Validation applied the maps once. The current script uses one application for calibration too. [Archived code](https://github.com/mbdalpha/radeon-fhe-llm/blob/7262659/results/screen_ssm_additional_folds.py)

The archived screen kept the 12 verified maps fixed and fit one additional block at a time. Validation scored the same 2,560 WikiText-2 tokens as the twelve-block comparison and reproduced the control. [Validation measurements](radeon-ssm-extra-normalization.json)

| Additional block, zero-based | Validation perplexity | Next-token agreement with original checkpoint |
|---|---:|---:|
| Twelve-block control | 33.468 | 92.46% |
| 7 | 33.693 | 91.41% |
| 9 | 33.681 | 91.80% |
| 10 | 33.679 | 91.72% |
| 13 | 33.687 | 91.56% |

The thresholds require perplexity within 4% of the original checkpoint's 32.374 and at least 92% next-token agreement. Each extension missed both thresholds. Block 9 had the highest agreement among the extensions, with 2,350 of 2,560 matches. The 12-block layout remains the tested encrypted model. This screen ended at plaintext validation.

Use the [same checkpoint and data files](#fit-shared-normalization-on-the-adapted-models-activations), the eight-block map archive, and the twelve-block affine map archive.

```bash
env PYTHONPATH="$PWD/pretrained" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
	python results/screen_ssm_additional_folds.py \
	--checkpoint "$checkpoint" --tokenizer pretrained/inputs/tokenizer.json \
	--train "$wiki/train.parquet" --validation "$wiki/validation.parquet" --test "$wiki/test.parquet" \
	--previous results/radeon-ssm-parallel-branches.json --previous-maps "$previous_maps" \
	--base results/radeon-ssm-affine-normalization.json --base-maps "$run/affine-maps.npz" \
	--out "$run/extra-folds.json" --maps "$run/extra-folds.npz"
```

Block 9 was selected for a second fit because it had the highest next-token agreement among the rejected extensions. The archived replay refit blocks 14 through 23 with block 9 folded and the earlier maps fixed. On the same validation tokens, perplexity was 33.678 and agreement was 2,347 of 2,560 tokens. The frozen-map version had perplexity 33.681 and 2,350 matches. The refit missed both validation thresholds, so it did not proceed to an encrypted run. [Suffix refit measurements](radeon-ssm-normalization-refit.json)

To repeat the suffix refit, add `--refit-from "$run/extra-folds.json"` to the same command and use different output paths.

A third fit adjusted block 9's affine map to match the channel output. The optimization used the existing training windows and chose the update by channel error on 1,280 separate ranking tokens from the training split. The map still folds into the same projections. Ranking mean squared error fell from 2.389 × 10⁻⁷ to 2.372 × 10⁻⁷. On WikiText-2 validation, perplexity was 33.686 and agreement was 2,351 of 2,560 tokens. Both values missed the existing thresholds. [Channel-output fit measurements](radeon-ssm-channel-output-fit.json)

To repeat the channel-output fit, add `--channel-fit-from "$run/extra-folds.json"` to the screening command and use different output paths.

Block 9 missed both thresholds on the same validation split. [Corrected replay and two polynomial refits](radeon-ssm-gate-readapt.json) [Time-readout trial](radeon-ssm-time-readout-refit.md)

#### Measure factored refresh over the full adapted checkpoint

The RX 5700 XT evaluated all 24 blocks for each reply. The client selected token IDs 806 and 369, matching the plaintext oracle. The evaluator carried encrypted recurrent state between replies. Each reply used 35 ciphertext refreshes. The two replies ran 3,072 OpenCL projection groups. The factored layout used 22 GPU key-switch products per refresh, for 1,540 products in total. The initial request sent 4.563 GB of encrypted input and evaluation keys. The Radeon reported active in all 1,024 power samples. [Full factored run](tuned-radeon-factored-full.json)

| Interval | Stock refresh | Factored refresh | Observed time reduction |
|---|---:|---:|---:|
| First reply, including setup | 1,112.107 s | 1,038.486 s | 6.62% |
| Follow-up reply | 1,055.576 s | 1,007.326 s | 4.57% |
| Follow-up time spent in refresh | 574.778 s | 529.759 s | 7.83% |

Each layout ran once in its own session on the same GPU, checkpoint, affine maps, and public prompt. Follow-up timing starts at the first reply. The factored follow-up finished 48.250 seconds sooner. The measured refresh intervals account for 45.019 seconds of that difference. [Stock reference](tuned-radeon-affine-normalization-full.json)

To repeat the factored run, apply the [factored layout patch](radeon-factored-state.patch) to the packed evaluator used for the full adaptation and rebuild. Set `RADEON_TEST_FACTORED_BOOTSTRAP=1` for the [full-generation command](#run-the-full-adapted-checkpoint) and add `--factored-bootstrap` to the verifier options. Use the same affine export, normalization fits, and generation oracle.

#### Verify full-model state renewal with wider normalization

The RX 5700 XT matched all four plaintext replies on one two-token public prompt. The evaluator completed 120 block evaluations. It saved all 24 recurrent checkpoints at input position four and renewed them at position five. The client held the secret key and selected each reply. [Verified full-model measurements](tuned-radeon-factored-wider-prefill.json)

The original normalization ranges returned token ID 3645 on the fourth reply. The wider ranges returned the reference ID 556 with the same checkpoint and normalization adapter. [Earlier divergence](tuned-radeon-factored-prefill-divergence.json)

| Reply | Encrypted input positions | Ciphertext refreshes | Wall time |
|---|---:|---:|---:|
| 273 | 2 | 70 | 2,058.144 s |
| 611 | 1 | 35 | 1,008.261 s |
| 999 | 1 | 35 | 1,343.293 s |
| 556 | 1 | 59 | 1,371.672 s |

The first interval includes setup and both prefill positions. Later intervals start at the previous reply. The fourth reply spent 893.846 seconds in refresh. The measurements cover one session and one renewal cycle.

Export the wider normalization ranges and apply the factored layout patch from the preceding section. In the full-generation command, read the model files, fits, and client head from the wider export. Replace each reference to `"$adapted/generation-oracle.json"` with `"$patches/tuned-radeon-factored-wider-prefill.json"` to use the same public prompt and plaintext reference. Set `RADEON_TEST_FACTORED_BOOTSTRAP=1` for generation and pass `--factored-bootstrap` to the verifier. [Wider export](../README.md#export-the-wider-normalization-ranges) · [Full-generation command](#run-the-full-adapted-checkpoint)

### Full tuned generation with compact time mixing

The RX 5700 XT evaluated both replies through all 24 blocks. The client matched the native checkpoint's token IDs 806 and 369. The evaluator used the compact time-mix circuit in 21 blocks and kept the streaming circuit in blocks 4, 5, and 6, counting from zero. The session sent 4,626,932,477 startup bytes and ran all 3,600 expected Radeon key-switch products. [Measured result](tuned-radeon-compact.json)

| Reply | Refreshes | Wall time | Sum of refresh time |
|---|---:|---:|---:|
| 806 | 50 | 28 min 57 s | 14 min 25 s |
| 369 | 50 | 27 min 35 s | 14 min 14 s |

The first interval starts at client launch and includes key setup and transfer over a local pipe. The second starts at the first reply. The earlier Radeon run took 49 min 00 s and 47 min 54 s on the same tuned checkpoint. Each build ran once. Key trimming, channel residual scale alignment, and the compact circuit changed together. [Earlier Radeon run](tuned-radeon-full.json)

Start from the measured base revision and apply the patches in order. The patch stack reconstructs every evaluator source file used in the run.

```bash
patches="$PWD/results"
git worktree add --detach ../radeon-compact 8318ba673b998f28f3d8e154ea878e42e0358f07
cd ../radeon-compact
for patch in scale-aligned-14-prime seeded-session radeon-refresh trimmed-seeded-session \
  compact-time-branch combined-compact-session; do
  git apply --check "$patches/$patch.patch" && git apply "$patches/$patch.patch" || exit 1
done
go -C ckks build -p 2 -o radeon-ckks .
```

Use the [tuned checkpoint, client head, and fits](#reproduce-the-scale-aligned-profile). Start the [long Radeon heartbeat](#reproduce-full-tuned-generation-with-radeon-key-switching). Pass `RADEON_SEEDED_SESSION=trimmed`, `RADEON_GPU_REFRESH=1`, and `RADEON_COMPACT_TIME_BRANCH=1` to the same two-reply command. Verify the resulting token and evaluator logs with the compact profile.

```bash
python3 "$patches/verify-full-radeon.py" --compact tuned-radeon-tokens.jsonl tuned-radeon-evaluator.log
```

[Perseus comparison experiment on Blackwell](perseus-blackwell.md)

### Reproduce the scale-aligned profile

Apply the [experimental patch](scale-aligned-14-prime.patch) in a separate checkout. It reconstructs the measured circuit from the published source at revision `fd86db86638dfc3772551df224c586a64d0f7295`. Then build with the OpenCL environment described in the README.

```bash
git apply --check results/scale-aligned-14-prime.patch
git apply results/scale-aligned-14-prime.patch
go -C ckks build -p 2 -o radeon-ckks .
```

The rebuilt binary's `-parameters` report matched the report from the measured binary byte for byte.

Use the 24-block export and client head for the tuned checkpoint with weight archive SHA-256 `5c9fabe1b3fbaab3c9f670b6263a6dfa7ccd474353eed62e81e0c7a3ebdc9719`. The [training recipe](../README.md#fine-tune-the-polynomial-checkpoint) generates a checkpoint and exports the necessary files. A separate training run can produce different weights and token choices. Use public inputs with this profile.

```bash
set -euo pipefail
reference=pretrained/work/candidate-reference
model=pretrained/work/candidate-model
checkpoint=pretrained/work/candidate/pbd430a_weights.npz
test "$(sha256sum "$checkpoint" | cut -d ' ' -f1)" = \
  5c9fabe1b3fbaab3c9f670b6263a6dfa7ccd474353eed62e81e0c7a3ebdc9719
python pretrained/fit_variance_normalization.py --fixtures "$reference" \
  > "$reference/variance-fits.json"
blocks=(-model "$model/pbd430a-block.bin")
for i in $(seq -w 1 23); do blocks+=(-model "$model/pbd430a-block-$i.bin"); done

printf '%s\n' '[510]' | env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  RADEON_VARIANCE_BIAS_FITS="$reference/variance-fits.json" \
  ckks/radeon-ckks -block-log-n 16 "${blocks[@]}" \
  -head "$reference/client-head.bin" -generate 2 | tee tuned-token.jsonl
jq -se 'map(.token_id) == [806,369]' tuned-token.jsonl
```

### Reproduce full tuned generation with Radeon key switching

Use the scale-aligned profile, checkpoint, and model paths above. Apply the seeded-session and Radeon refresh patches in that order. Rebuild the evaluator with the same OpenCL environment.

```bash
git apply --check results/seeded-session.patch
git apply results/seeded-session.patch
git apply --check results/radeon-refresh.patch
git apply results/radeon-refresh.patch
go -C ckks build -p 2 -o radeon-ckks .
```

To keep the Radeon active for the full run, build the heartbeat with a three-hour limit. Start it in a separate terminal with the same OpenCL loader as the evaluator.

```bash
sed 's/tick <= 720/tick <= 5400/' results/radeon-heartbeat.c > radeon-heartbeat-long.c
cc -std=c11 -O2 -Ickks -Ickks/include radeon-heartbeat-long.c ckks/opencl.c \
  -lOpenCL -o radeon-heartbeat-long
RUSTICL_ENABLE=radeonsi ./radeon-heartbeat-long 'RX 5700 XT'
```

After the heartbeat prints its first verified tick, run generation and keep the client replies and evaluator log separate. Stop the heartbeat after generation finishes.

```bash
set -euo pipefail
printf '%s\n' '[510]' | env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB \
  RADEON_VARIANCE_BIAS_FITS="$reference/variance-fits.json" \
  RADEON_SEEDED_SESSION=1 RADEON_GPU_REFRESH=1 \
  ckks/radeon-ckks -block-log-n 16 -gpu 'RX 5700 XT' "${blocks[@]}" \
  -head "$reference/client-head.bin" -generate 2 2> tuned-radeon-evaluator.log \
  | tee tuned-radeon-tokens.jsonl
python3 results/verify-full-radeon.py tuned-radeon-tokens.jsonl tuned-radeon-evaluator.log
```

The verifier checks both native token choices, all 48 ordered block evaluations, the refresh totals, the seeded request size, and the Radeon key-switch product count for this checkpoint and profile.
