# Encrypted GPT-2 generation on Blackwell

One RTX PRO 6000 Blackwell Server Edition ran all 12 GPT-2 small blocks, the encrypted token selector, and encrypted feedback for a three-token public prompt. Perseus returned token IDs `[326, 338, 257, 922]`. All four matched the plaintext model. The driver reported 12 seconds for prompt evaluation and generation after setup. Its process took 53.88 seconds, including program preparation and key setup. This is one run. [Perseus generation driver](https://github.com/gladia-research-group/perseus/blob/d1728ff6c2011533f72c81d063da4c141d2e262f/python/perseus/examples/gpt2/run_generate.py)

The same GPU compiled and evaluated the HEAT-adapted GPT-2 checkpoint under a new bootstrap plan. At the first reply, the decrypted logits ranked the reference token `345` first. The encrypted token selector chose `326`. The four-token generation check failed. [Public HEAT checkpoint](https://huggingface.co/gladia/heat-gpt2-small-openwebtext)

A separate run fed six fixed token inputs through all 12 HEAT blocks. The decrypted logits ranked the plaintext reference first at all six positions. The encrypted token selector missed at all six. This isolates a selector failure without feeding an incorrect reply back into the model. The forward pass median was 1.194 seconds over five positions after the first. [Perseus fixed-input decode driver](https://github.com/gladia-research-group/perseus/blob/d1728ff6c2011533f72c81d063da4c141d2e262f/python/perseus/examples/gpt2/run_decode.py)

The GPU reported 97,887 MiB of memory and driver 595.112.07. The build used CUDA 13.2.86. The reference driver creates keys in its own process and decrypts logits to check fidelity. Feedback uses the encrypted token selector. The check covers public inputs on one host. A hardware-only comparison would hold the model and evaluator fixed. The Radeon experiment used a different model and evaluator. [Radeon result](radeon-5700xt.md#full-tuned-generation-with-compact-time-mixing)

## Reproduce the standard GPT-2 run

Build [Perseus at the measured revision](https://github.com/gladia-research-group/perseus/tree/d1728ff6c2011533f72c81d063da4c141d2e262f) on a CUDA 13.2 Blackwell host. Run the following in the Perseus checkout with its Python environment active.

```bash
source scripts/local_env.sh
export STEPS_T=16
mkdir -p .cache
curl -fsSL https://raw.githubusercontent.com/gladia-research-group/perseus/ee3e0a47d05dc0abc65c08417e9fa95028f2c913/speedrun/prompts/dev.json \
  -o .cache/gpt2-public-prompts.json
python -c 'import json, numpy as np; doc = json.load(open(".cache/gpt2-public-prompts.json")); assert doc["tokenizer"] == "openai-community/gpt2"; np.save(".cache/reference-window.npy", doc["prompts"][0])'
perseus-export --model openai-community/gpt2 --out .cache/models/openai-community/gpt2
python scripts/utils/gen_gpt2_oracle.py --model openai-community/gpt2 \
  --pool .cache/reference-window.npy --pool-offset 0 --T 16 \
  --out .cache/oracle/gpt2/all_blocks_io
time -p python -u -m perseus.examples.gpt2.run_generate \
  --prompt 3 --tokens 4 --device 0 --work-dir .cache/gpt2-reference-run
```

The driver should report prompt IDs `[5211, 345, 892]`, the four matching replies, and `PASS`. The exported weight archive in the measured run had SHA-256 `e0f2b583e9ef13d47b7cd7089a6e3d96e5a5628f36e118e25a0a53880a261220`.

## Reproduce the HEAT diagnostic

Export the HEAT checkpoint and build a plan for its shipped approximations. Use the same public prompt and CUDA build. The HEAT configuration uses the earlier softmax reciprocal. Allow the planner to place refreshes without the standard checkpoint's site restrictions. Cap the level entering the encrypted token selector's refreshes at 50.

```bash
config="$PWD/python/perseus/configs/model/approximation/gpt2_heat_n32/configs.json"
io="$PWD/.cache/oracle/gpt2_heat/all_blocks_io"
weights="$PWD/.cache/models/gladia/heat-gpt2/heat/weights.bin.zip"
reference=bootstrap_placements/gpt2_decode/PLAN_CMD.txt
graph="$PWD/graphs/local_heat_gpt2_legacy_recip"
plan=local_heat_gpt2_cutmax_cap

perseus-export --model openai-community/gpt2 --checkpoint gladia/heat-gpt2-small-openwebtext \
  --tag heat --out .cache/models/gladia/heat-gpt2
python scripts/utils/gen_gpt2_oracle.py --model openai-community/gpt2 \
  --checkpoint gladia/heat-gpt2-small-openwebtext --pool .cache/reference-window.npy \
  --pool-offset 0 --T 16 --out "$io"

read -ra runtime <<< "$(sed -n 's/^runtime=//p' "$reference" | sed 's/SM_CHEB_GS=1/SM_CHEB_GS=0/')"
runtime_flags=()
for setting in "${runtime[@]}"; do runtime_flags+=(--set "$setting"); done
python -u -m perseus.examples.gpt2.run_decode --fake --tokens 1 --argmax \
  --capture "$graph" --configs "$config" --weights "$weights" --io-dir "$io" \
  --set CORRECTION_FACTOR=6 "${runtime_flags[@]}"

read -ra base_recipe <<< "$(sed -n 's/^recipe=//p' "$reference")"
recipe=()
for setting in "${base_recipe[@]}"; do
  case "$setting" in
    FORBID_STEPS=*|PLAN_SITE_CF=*|PLAN_REFRESH_ENV_CAP_STEPS=*) ;;
    *) recipe+=("$setting") ;;
  esac
done
recipe+=("PLAN_REFRESH_ENV_CAP_STEPS=cutmax:50,tail:50")
for stage in blocks argmax feedback; do
  env "${recipe[@]}" bash python/perseus/examples/gpt2/make_plan.sh "$graph" "$plan" "$stage"
done
sed 's|^configs=.*|configs=configs/model/approximation/gpt2_heat_n32/configs.json|;s|^graph=.*|graph=graphs/local_heat_gpt2_legacy_recip|;s/SM_CHEB_GS=1/SM_CHEB_GS=0/' \
  "$reference" > "bootstrap_placements/$plan/PLAN_CMD.txt"

time -p python -u -m perseus.examples.gpt2.run_generate \
  --prompt 3 --tokens 4 --device 0 --work-dir .cache/heat-reference-run \
  --plan "bootstrap_placements/$plan" --configs "$config" --weights "$weights" --io-dir "$io"
```

The run reported `FAIL` after returning `[326, 447, 34279, 4263]`. The plaintext HEAT reference was `[345, 460, 466, 326]`. The test covers one public prompt. The exported HEAT weight archive had SHA-256 `376fc727e2880a3a57d7831c23c68e97be38610ef0214ae7e834a47136911fde`.

Run the fixed-input decode with the same plan and weights. Read the separate `top1` and `cutmax` counters. The driver's final `PASS` applies to its logit checks.

```bash
time -p python -u -m perseus.examples.gpt2.run_decode \
  --tokens 6 --device 0 --argmax --check --work-dir .cache/heat-known-run \
  --plan "bootstrap_placements/$plan" --configs "$config" --weights "$weights" --io-dir "$io"
```

## Generate with client-side token selection

The split client decrypts the logit frame and selects a token. The client adds the token and position embeddings, encrypts the resulting row, and sends it to the upstream evaluator. The evaluator keeps the encrypted key-value cache and runs all 12 HEAT blocks plus the vocabulary projection on ciphertexts. The client closes the Unix socket before decrypting the final reply. [Client source](../transformer/client_greedy.py) · [Perseus split evaluator](https://github.com/gladia-research-group/perseus/blob/d1728ff6c2011533f72c81d063da4c141d2e262f/python/perseus/serve/gpt2_decode.py)

One RTX PRO 6000 served the model over a Unix socket. The unprivileged evaluator had a separate OS user on the same host, and its session reported `has_secret: false`. The evaluator's user lacked access to the client's work directory. Both runs matched all four plaintext reference tokens. [Split generation measurements](perseus-heat-client.json)

| Public prompt | Prompt tokens | Correct replies | Key exchange and setup | Prompt and generation |
|---|---:|---:|---:|---:|
| First GPT-2 development window | 3 | 4 of 4 | 60.91 s | 8.23 s |
| `The capital of France is` | 5 | 4 of 4 | 53.75 s | 10.51 s |

Each prompt ran once in its own session. Setup starts at the Unix socket connection and includes program preparation, evaluation-key generation, transfer, and evaluator initialization. The first run prepared its model cache. The second reused that cache. The client sent about 8.3 GB of evaluation keys per session. Each encrypted input was 7,603,282 bytes and each encrypted logit frame was 2,097,414 bytes. Use public prompts for this experiment. Private prompts still require independent review of the evaluator and the feedback visible between replies.

Reuse the CUDA build, weights, and capped HEAT plan from the diagnostic. Set `radeon_repo` to the absolute path of this repository, then run the following in the Perseus checkout with its Python environment active.

```bash
source scripts/local_env.sh
model="$PWD/.cache/models/gladia/heat-gpt2/heat"
plan="$PWD/bootstrap_placements/local_heat_gpt2_cutmax_cap"
run=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -u -m perseus.serve.gpt2_decode server \
  --addr "$run/decode.sock" --plan "$plan" --weights "$model/weights.bin.zip" \
  --work-dir "$run/server" &
server_pid=$!
trap 'kill -TERM "$server_pid" 2>/dev/null || true' EXIT
printf '%s\n' '[5211,345,892]' | python "$radeon_repo/transformer/client_greedy.py" \
  --socket "$run/decode.sock" --plan "$plan" --embeddings "$model/client.npz" \
  --work "$run/client" --tokens 4
wait "$server_pid"
trap - EXIT
```

## Reuse the evaluation keys across prompts

Start the session evaluator in a fresh directory. Pass `--session-positions` to the client to read one JSON array of token IDs per line. The client prints each reply as a JSON line while the session stays open. It closes the connection at end of input. The position limit includes the prompt and all but the final generated token. Use a limit from 3 to 16.

```bash
run=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -u "$radeon_repo/transformer/serve_greedy.py" \
  --socket "$run/decode.sock" --plan "$plan" --weights "$model/weights.bin.zip" \
  --work-dir "$run/server" &
server_pid=$!
trap 'kill -TERM "$server_pid" 2>/dev/null || true' EXIT
development='[5211,345,892]'
france='[464,3139,286,4881,318]'
printf '%s\n' "$development" "$france" "$france" "$development" "$france" | \
  python "$radeon_repo/transformer/client_greedy.py" --session-positions 8 \
  --socket "$run/decode.sock" --plan "$plan" --embeddings "$model/client.npz" \
  --work "$run/client" --tokens 4
wait "$server_pid"
trap - EXIT
```

One client owns each evaluator session. At the start of each later request, the evaluator stages the position-zero plaintexts and supplies zeroes as inputs to the attention cache. Position zero writes the cache that later positions read. The standard evaluator keeps the compiled programs and evaluation keys loaded for the connection. [Client](../transformer/client_greedy.py) · [Session evaluator](../transformer/serve_greedy.py)

On one RTX PRO 6000, a single session handled five requests and returned all 20 reference tokens. The test sent each new prompt after receiving the previous reply. Each of the four follow-up requests sent zero evaluation-key bytes. The evaluator's full wire counter accounted for one 8.3 GB bundle and 36 encrypted input positions. The follow-up requests took 9.51 to 12.33 seconds each, including prompt evaluation and four generated tokens.

The test bracketed the five requests with two fresh sessions on the same GPU. Each fresh session sent an 8.3 GB bundle. Setup took 101.59 seconds for the development prompt and 95.75 seconds for the France prompt. The earlier fresh session populated the model's disk cache. The key-reuse session used that cache and took 96.56 seconds to set up its own connection. All fresh and reused requests matched the plaintext reference. [Per-request measurements](perseus-heat-key-reuse.json)

Use public prompts with a trusted evaluator for this experiment. The client decrypts replies while the socket is open. The evaluator sees each request boundary and the number of positions.

## Build the client without CUDA

Set `radeon_repo` to the absolute path of this repository. Apply the [client build patch](perseus-cpu-client.patch) to a separate checkout on the Linux client machine. Build with Cargo's default features disabled. The extension includes the upstream plan configuration, CKKS client, and wire formats. The GPU evaluator continues to use the normal Perseus build.

```bash
git clone https://github.com/gladia-research-group/perseus.git perseus-client
cd perseus-client
git checkout --detach d1728ff6c2011533f72c81d063da4c141d2e262f
git apply "$radeon_repo/results/perseus-cpu-client.patch"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
PYO3_PYTHON="$VIRTUAL_ENV/bin/python" cargo build --locked --release -p pc-py --no-default-features
cp target/release/lib_pc.so python/perseus/_pc.abi3.so
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python "$radeon_repo/results/verify-perseus-cpu-client.py" \
  --plan "$PWD/bootstrap_placements/gpt2_decode"
```

The verifier checks seeded CKKS round trips, a rotation key's algebraic relation, and public-key encryption. It exercises the normal client CLI over a Unix socket. The test process encrypts synthetic logits and the client decodes four expected token IDs across two requests. The client sends one evaluation-key bundle. The test passed with the default `n32` client configuration and with the stock GPT-2 plan's `n32sph` configuration. The Linux extension links to standard system libraries and has no CUDA dependency.

Give the client its own copy of the HEAT `client.npz` archive and plan directory. Pass those paths to `client_greedy.py`. The client generates and retains the secret key in its process.

## Connect a separate client through a private tunnel

The CPU-only client on an AMD Radeon devbox ran two public prompts against a temporary RTX PRO 6000 on a separate host. The server evaluated all 12 HEAT blocks on ciphertexts. The client held the decryption key and selected all eight reference tokens correctly. The evaluator's bundle-loading check reported `has_secret: false`. The client and evaluator wire counters agreed, and Runpod showed no public evaluator ports. [Cross-host measurements](perseus-heat-cross-host.json)

The evaluation bundle contained 8,303,072,286 bytes and took 22 minutes 7 seconds to receive. Setup took 24 minutes 6 seconds, including client key generation, transfer, and evaluator initialization. The first request took 142.27 seconds after setup. The second took 251.62 seconds and reused the keys. These request times include their six and eight encrypted input positions, respectively, and four generated tokens each. The outbound relay used for this run makes the transfer time part of the measured request time.

The stock forwarding tunnel moved about 0.4 MB/s in two samples during a partial bundle upload. A probe with a larger client buffer also reached its timeout before delivering 64 MiB. The completed run used a separate encrypted file-transfer path for the bundle. This is one cross-host session with two prompts. Private prompt readiness against an active evaluator remains unverified.

Start the session evaluator on a Unix socket on the GPU host. The helper connects that socket to a loopback TCP port. Use the same version of [Magic Wormhole](https://github.com/magic-wormhole/magic-wormhole.rs/releases/tag/0.8.1) on both hosts. The benchmark build applies the [256 KiB forwarding buffer patch](wormhole-forwarding-buffer.patch) to version 0.8.1 and runs `cargo build --locked --release -p magic-wormhole-cli --no-default-features`.

On the GPU host, run the helper with the evaluator's socket path. Read the selected port from the helper's `listening` line and set `server_port` to that value.

```bash
python "$radeon_repo/transformer/forward_once.py" loopback-to-unix "$server_socket" 0
```

In another terminal on the GPU host, start the tunnel and share its one-time code through a private channel.

```bash
wormhole-rs forward serve --force-relay --code-length 12 --no-qr "127.0.0.1:$server_port"
```

On the client host, choose a free loopback port and set `client_port` to it. Enter the one-time code when prompted.

```bash
wormhole-rs forward connect --force-relay --bind 127.0.0.1 --port "$client_port"
```

In another terminal on the client host, create a private directory and run the helper there. Pass the new Unix socket path to the CPU-only client using `--socket`. The helper handles one connection and prints its byte counters on exit.

```bash
run=$(mktemp -d)
python "$radeon_repo/transformer/forward_once.py" unix-to-loopback "$run/client.sock" "$client_port"
```

The tunnel relays an authenticated, encrypted byte stream. Its service can observe connection metadata. The client and GPU evaluator still exchange CKKS ciphertexts inside the tunnel. This experiment uses public prompts and a trusted evaluator.

### Transfer the evaluation bundle separately

The evaluation bundle can travel through [Runpod's file transfer CLI](https://github.com/runpod/runpodctl/releases/tag/v3.1.1). The client and evaluator exchange a size and SHA-256 digest over the tunnel, and the evaluator verifies the received file before loading it. The client still generates every evaluation key locally.

On the GPU host, create an empty private directory for `HEAT_BULK_WORK` under the session evaluator's work directory, on the same filesystem. Start `serve_greedy.py` through the wrapper. Set `HEAT_BULK_WORK` in the evaluator's environment.

```bash
python "$radeon_repo/transformer/bulk_bundle.py" receive "$radeon_repo/transformer/serve_greedy.py" \
  --socket "$server_socket" --plan "$plan" --weights "$model/weights.bin.zip" --work-dir "$server_work"
```

On the client host, set `HEAT_BULK_WORK` to an empty private directory and set `HEAT_RUNPODCTL` to the path to `runpodctl`. Start `client_greedy.py` through the wrapper with the same client arguments as before.

```bash
python "$radeon_repo/transformer/bulk_bundle.py" send "$radeon_repo/transformer/client_greedy.py" \
  --socket "$run/client.sock" --plan "$plan" --embeddings "$model/client.npz" \
  --work "$run/client" --session-positions 8
```

## Measure smaller encrypted input frames

The client reproduced the 7,603,282-byte input frame at level 22 on the `n32sph` chain. Fresh encryption at level 50 used five primes and produced a 1,311,052-byte frame. The client checked all 32,768 slots at each of 14 public HEAT input positions under two independently generated keys. The five-prime frame used the existing seeded wire format without coefficient rounding. [Round-trip measurements](perseus-heat-ingress.json)

The isolated dense bootstrap gives a degree-1 output at level 24 for the level-50 frame. The original decoder starts at level 22. Three-prime level-52 inputs land at level 30. Two-prime level-54 inputs exceed this plan's bootstrap input limit even though their local round trip succeeds.

Run the check with the CPU-only client build active. Set `plan` to the HEAT plan directory and `embeddings` to the verified HEAT `client.npz` archive. The script checks the plan contract and embedding digest and prints the frame sizes and slot errors as JSON.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=2 \
  python "$radeon_repo/results/verify-heat-ingress.py" --plan "$plan" --embeddings "$embeddings"
```

### Run the compact input through the decoder

The compact evaluator adds one dense bootstrap at the start of block 0. The output lands at level 24. The revised placement updates the affected level pins and preserves the six original refresh routes. The strict compiler accepted all 12 blocks and the vocabulary head. Block 1 still starts at level 42.

On one RTX PRO 6000, the control and compact evaluators each completed six requests over a Unix socket. Both evaluators ran as a separate user from the client and reported that they held no secret key. Each profile matched four generated tokens on each of two public prompts in three repeats. The compact profile reduced the encrypted input frame size per position by 82.8%. Each reply was about 2.10 MB, and each session sent about 8.3 GB of evaluation keys. [GPU measurements](perseus-heat-compact-gpu.json)

The timing sample includes all 36 positions from requests 2 through 6 in each profile, including the first position of each of those requests. The control median was 1.28 s and the range was 1.24 to 2.89 s. The compact median was 1.22 s and the range was 1.20 to 3.08 s. The control group ran first, followed by the compact group. The fixed run order leaves the compute effect of the input change unresolved.

Use the archived capped HEAT placement from the diagnostic. Its original `block_0_placement.json` has SHA-256 `a466791e725bb38e3b8788ec78860417a56dfb82bcfc17fe48475b801a93f0c4`. Copy the plan and apply the compact placement patch. Start the experimental evaluator from the benchmark revision. Run `client_greedy.py` from that same revision with the patched plan and `--session-positions 8`. The client reads the input level from the evaluator and uses the existing seeded wire format. [Compact placement patch](heat-compact-block0.patch)

```bash
compact_source="$run/compact-input-source"
git -C "$radeon_repo" worktree add --detach "$compact_source" 0372e0d24b9b42824e30992a536d6fed8037be94
compact="$run/compact-plan"
cp -a "$plan" "$compact"
patch --directory "$compact" -p1 < "$compact_source/results/heat-compact-block0.patch"
CUDA_VISIBLE_DEVICES=0 python -u "$compact_source/transformer/serve_compact_probe.py" \
  --socket "$run/compact.sock" --plan "$compact" --weights "$model/weights.bin.zip" \
  --work-dir "$run/compact-server"
```

### Measure the compact frames over direct TLS

The direct TLS bridge carried synthetic messages with the same byte lengths as the HEAT ciphertexts. It sent each input to a remote process and carried a 2,097,414-byte reply back to the devbox. The remote process hashed each input, and the client checked both hashes. Five alternating measurements per profile followed one warmup pair on the same connection. [Raw measurements](perseus-heat-direct-wan.json)

The original input took a median of 15.65 s per round trip, with a range of 11.45 to 17.23 s. The compact input took a median of 3.26 s, with a range of 1.84 to 3.78 s. These times measure the transport and checksum work. The separate on-device experiment measured the 12-block decoder. A combined run for the compact decoder over this path remains open.

The direct stream delivered about 0.51 MB/s during the evaluation-key upload. The trial stopped the upload after the evaluator received 79,567,872 bytes. A retry assigned the bundle to encrypted file transfer, but the client hit its timeout waiting for the shared devbox lock before generating keys. Rotation keys accounted for about 95% of the original 8.3 GB bundle. Banded model rotation keys cut the generated bundle to 7.14 GB in a same-host trial. The GPU rejected the mixed digit layouts before generation.

Build the [one-session TLS bridge](../transformer/forward_tls.go) with Go. Generate a TLS server certificate with DNS name `heat-evaluator.invalid` on the evaluator. Generate a separate TLS client certificate on the client. Copy only the peer's public certificate to each host over a trusted channel. The bridge requires TLS 1.3 and a trusted client certificate before it opens the evaluator's Unix socket.

```bash
CGO_ENABLED=0 go build -o forward_tls "$radeon_repo/transformer/forward_tls.go"
python "$radeon_repo/results/verify-forward-tls.py" ./forward_tls
```

Use the [wire measurement program](measure-heat-wire.py) on both sides to reproduce the transport timings. Start it with `evaluator` and the evaluator's Unix socket path. Start the bridge on that host with `-role evaluator`, that socket in `-socket`, and the TCP bind address in `-address`. Supply the local `-cert`, `-key`, and trusted `-peer` on both hosts. Start the client bridge with `-role client`, its own new `-socket`, and the evaluator's mapped TCP address. Run the measurement program with `client` and the client bridge's Unix socket.

Read the one-time transfer code from `sender-private.log` in the client's `HEAT_BULK_WORK` directory. Deliver the code privately to the evaluator operator. On the GPU host, run the receiver as the evaluator's OS user.

```bash
cd "$HEAT_BULK_WORK"
runpodctl receive "$code" && touch done
```

## Fold block LayerNorm into the projections

Each folded LayerNorm keeps the model's centering and replaces its input-dependent denominator with a fixed calibration value. Fine-tune the model with that denominator, then absorb the centering, gain, and bias into the following query, key, and value or MLP projection. The resulting block bypasses LayerNorm. The vocabulary projection still follows the original final LayerNorm.

An RTX PRO 6000 ran one training trial per variant. Each trial used the same 512,000 sampled tokens from WikiText-2 raw, the same optimization settings, and the original HEAT model as the distillation teacher. The equally fine-tuned control kept all LayerNorms. WikiText test perplexity covers 282,368 scored tokens in 128-token windows. LAMBADA English last-word exact match covers all 5,153 test examples. [Measurements](perseus-heat-frozen-norm.json)

| Checkpoint | Block LayerNorms folded | WikiText-2 test perplexity | LAMBADA exact match |
|---|---:|---:|---:|
| Original HEAT | 0 | 80.33 | 30.35% |
| Fine-tuned HEAT | 0 | 39.62 | 31.15% |
| Last six blocks | 12 | 41.11 | 29.38% |
| All 12 blocks | 24 | 41.71 | 29.21% |

The 24-fold variant had 5.3% higher WikiText perplexity and 1.94 percentage points lower LAMBADA exact match than the matched fine-tuned control. The biggest absolute logit difference after folding and reloading was 2.25 × 10⁻⁴ across one batch of 1,024 held-out positions. All 1,024 top choices matched the training model in that batch. The language benchmarks use exact plaintext nonlinearities. [HEAT training approach](https://arxiv.org/abs/2609.01730) · [Prior GPT-2 LayerNorm removal study](https://arxiv.org/abs/2409.13710)

Use the GPT-2 config and tokenizer at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. Use HEAT `model.pt` at `3fd32c8ea2df198a08f626755a6dfda171643b4e`. Save the three WikiText-2 raw splits at revision `b08601e04326c79dfdd32d625aee71d232d685c3` as `train.parquet`, `validation.parquet`, and `test.parquet` in the input data directory. Use the `default` English LAMBADA test parquet at revision `900124bf3b8235c6daf21033af9948b3f07346c4`. The results record the input file digests. [GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) · [HEAT checkpoint](https://huggingface.co/gladia/heat-gpt2-small-openwebtext/tree/3fd32c8ea2df198a08f626755a6dfda171643b4e) · [WikiText files](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) · [LAMBADA file](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4/default/test)

Run the scripts with CUDA PyTorch, Transformers 4.57.6, and PyArrow 20.0.0. Set `base` to the tokenizer and config directory, `heat` to the HEAT checkpoint, and `data` to the directory containing the public evaluation splits.

```bash
python transformer/train_frozen_heat.py --base "$base" --heat "$heat" --data "$data" --out runs/frozen-heat
python transformer/evaluate_frozen_heat.py --base "$base" --heat "$heat" --data "$data/lambada.parquet" \
  --candidates runs/frozen-heat --control runs/frozen-heat --out runs/frozen-heat/lambada.json
```

Apply the [identity LayerNorm patch](perseus-heat-frozen-norm.patch) to Perseus at `d1728ff6c2011533f72c81d063da4c141d2e262f` and set `perseus` to that checkout. Export the candidate for the decode driver. The exporter checks the checkpoint hash, then compares the packed weights with PyTorch on one public prompt. The 24-fold export matched all 11 generated token IDs. Export produces a candidate circuit config with identity block norms and a 16-position reference for capture. The other polynomial settings come from the original HEAT config. Encrypted timing and fidelity require a fresh bootstrap plan and a ciphertext run.

```bash
PYTHONPATH="$perseus/python" python transformer/export_frozen_heat.py --base "$base" \
  --quality runs/frozen-heat/quality.json --checkpoint runs/frozen-heat/all.pt --variant all \
  --configs "$perseus/python/perseus/configs/model/approximation/gpt2_heat_n32/configs.json" \
  --out runs/frozen-heat/decode
```

The CPU simulator captured all 13 decode stages. The inherited polynomial settings overflowed at block 0's softmax reciprocal on the first token. The original verifier printed a pass because its threshold comparison accepted a non-finite KL divergence. The patch also makes the verifier reject non-finite scores. Re-fitting attention, GELU, and the final LayerNorm on 128 WikiText training windows still overflowed in block 0. Across the six France prompt and decode inputs, all six refitted outputs failed the numerical gate. A second refit run disabled the softmax and GELU folding optimizations, the reciprocal shortcut, and Chebyshev LayerNorm. It also failed at all six positions.

To reproduce the simulator, build the [CPU binding](perseus-cpu-client.patch) with the [capture feature patch](perseus-cpu-capture.patch) applied after it. Use the same Perseus revision as the export. Install SciPy 1.17.1 and NetworkX 3. Set `decode` to the absolute export directory, then run these commands from the Perseus checkout.

```bash
PYO3_PYTHON="$(command -v python)" cargo build --locked --release -j 2 -p pc-py \
  --no-default-features --features capture
cp target/release/lib_pc.so python/perseus/_pc.abi3.so
export PYTHONPATH="$PWD/python" STEPS_T=16
read -ra runtime < <(sed -n 's/^runtime=//p' bootstrap_placements/gpt2_decode/PLAN_CMD.txt |
  sed 's/SM_CHEB_GS=1/SM_CHEB_GS=0/')
switches=()
for setting in "${runtime[@]}"; do switches+=(--set "$setting"); done
python -m perseus.examples.gpt2.run_decode --fake --tokens 1 --structure-only \
  --capture "$decode/graph" --configs "$decode/configs.json" \
  --weights "$decode/folded/weights.bin.zip" --io-dir "$decode/oracle" \
  --set CORRECTION_FACTOR=6 "${switches[@]}"
```

The inherited configuration produces a non-finite KL divergence. The patched verifier rejects that score. Install OmegaConf 2.3.0 for the [refit script](../transformer/recalibrate_frozen_heat.py). Use the generated config with `--tokens 6` to reproduce the refit check.

```bash
PYTHONPATH="$perseus/python" python transformer/recalibrate_frozen_heat.py --base "$base" \
  --checkpoint runs/frozen-heat/all.pt --train-data "$data/train.parquet" \
  --configs "$decode/configs.json" --preset "$perseus/python/perseus/configs/approximation/gpt2.yaml" \
  --out "$decode/refit-configs.json"
```

## Run the folded decoder with bounded softmax

The inherited HEAT exponential stayed finite for a score of 6.8, inside its fitted interval of −14.78 to 12.97. The denominator was 47.08. Multiplying it by the reciprocal seed gave −20.31, outside Goldschmidt's convergence interval of 0 to 2. Both the scalar calculation and Perseus's packed simulator produced non-finite output. [Packed circuit check](verify-heat-softmax.py)

The new fit subtracts each head's first key score and sizes the reciprocal for a bounded denominator. This keeps the softmax probabilities unchanged in exact arithmetic. The packed simulator matched exact softmax within 2.14 × 10⁻⁴ across 672 synthetic head rows with 1 to 32 keys. All 12 layer fits covered the score differences in 128 disjoint calibration holdout windows from the WikiText training split. [Perseus reference key fitting code](https://github.com/gladia-research-group/perseus/blob/d1728ff6c2011533f72c81d063da4c141d2e262f/scripts/utils/fit_gpt2_decode_sink.py)

The fold also needs to preserve the original LayerNorm's mask for the real, active token lanes. With bounded softmax and the mask omitted, block 0's active attention output matched its exact reference to 7.11 × 10⁻¹⁵, but the MLP projection read other slots. Its scaled GELU input reached 3.35 while the exact active values stayed within 0.229. A fresh GELU fit still overflowed on those values. Restoring the mask gave all 16 reference predictions on the same public fixture. The remaining mask costs a ciphertext by plaintext multiplication at each folded site. [Mask patch](perseus-heat-folded-lane-mask.patch)

Perseus compiled all 12 blocks and the vocabulary head for three position classes. The plan used 67 explicit placements and 12 refreshes built into the circuit, for 79 bootstraps per position. One RTX PRO 6000 Blackwell ran eight positions on ciphertexts for the public France fixture. All eight predicted token IDs matched the plaintext reference. Warm decode had a median of 1.164 seconds across the seven positions after the first. The range was 1.135 to 1.182 seconds. This is one GPU run. Setup and the evaluation-key transfer are outside those times. [Measurements](perseus-heat-bounded-softmax.json)

Apply the lane mask patch after the identity LayerNorm patch. Build Perseus at the pinned revision with its GPU runtime. Use the export inputs above and run the fitter from the Radeon repository. The command uses the selected candidate, the public WikiText-2 train parquet, and the same GPT-2 preset as the earlier refit.

```bash
PYTHONPATH="$perseus/python:$perseus/scripts/utils" python transformer/fit_bounded_heat.py \
  --base "$base" --checkpoint runs/frozen-heat/all.pt --train-data "$data/train.parquet" \
  --configs "$decode/configs.json" --preset "$perseus/python/perseus/configs/approximation/gpt2.yaml" \
  --context 32 --out "$decode/bounded-configs.json" --report "$decode/fit-summary.json"
```

Run the following from the Perseus checkout with its Python environment active. Use an absolute `decode` path. Keep `SM_CHEB_GS=1` from the shipped runtime line for the bounded fit.

```bash
export PYTHONPATH="$PWD/python" STEPS_T=16
reference=bootstrap_placements/gpt2_decode/PLAN_CMD.txt
read -ra runtime < <(sed -n 's/^runtime=//p' "$reference")
switches=()
for setting in "${runtime[@]}"; do switches+=(--set "$setting"); done
cfg="$decode/bounded-configs.json"
graph="$decode/masked-graph"
weights="$decode/folded/weights.bin.zip"
python -m perseus.examples.gpt2.run_decode --fake --tokens 16 --capture "$graph" \
  --configs "$cfg" --weights "$weights" --io-dir "$decode/oracle" \
  --set CORRECTION_FACTOR=6 "${switches[@]}"

read -ra base_recipe < <(sed -n 's/^recipe=//p' "$reference")
recipe=()
for setting in "${base_recipe[@]}"; do
  case "$setting" in PLAN_SITE_CF=*|PLAN_REFRESH_ENV_CAP_STEPS=*) ;; *) recipe+=("$setting");; esac
done
recipe+=("PLAN_REFRESH_ENV_CAP_STEPS=tail:50")
plan="$PWD/bootstrap_placements/heat_folded_bounded"
env PYTHON="$(command -v python)" "${recipe[@]}" bash python/perseus/examples/gpt2/make_plan.sh \
  "$graph" heat_folded_bounded blocks
{
  printf 'configs=%s\ngraph=%s\nrecipe=%s\n' "$cfg" "$graph" "${recipe[*]}"
  printf '%s CORRECTION_FACTOR=6\n' "$(sed -n '/^runtime=/p' "$reference")"
} > "$plan/PLAN_CMD.txt"

python -m perseus.examples.gpt2.run_decode --tokens 8 --device 0 --check --plan "$plan" \
  --configs "$cfg" --weights "$weights" --io-dir "$decode/oracle" \
  --work-dir "$decode/gpu-check"
```

The split client then generated four tokens for each of two public prompts. The evaluator ran under a separate OS user on the same Blackwell host and reported that it had no secret key. All eight generated token IDs matched exact decoding with the same weights. The first request took 77.07 seconds to set up and sent 8,303,072,283 bytes of evaluation keys. The second reused the keys and sent zero evaluation-key bytes. The two requests took 11.80 and 8.83 seconds after setup, including all 14 input positions. [Split generation measurements](perseus-heat-bounded-softmax.json)

To replay the split check, use the same plan and weights with `transformer/serve_greedy.py` and `transformer/client_greedy.py` as in the key reuse example. Pass `"$decode/folded/client.npz"` for the embeddings and send the France and development prompts in that order. The setup and latency measurements cover a Unix socket on the GPU host. The remote connection and compact ingress experiments above used the original HEAT model.

## Reduce the folded decoder's evaluation bundle

The compact folded decoder accepts a 1,311,052-byte seeded input at level 50. Its first bootstrap lands at level 24. The strict compiler accepted all 12 blocks and the vocabulary head after updating 164 level pins in block 0. The ingress adds one bootstrap, bringing the position total to 80. [Folded placement patch](perseus-heat-folded-compact.patch)

The evaluator records the rotations it uses at each position in the session. For an eight-position session, it removed 21 unused rotation keys and stored 10 others at a lower top modulus. The latter rotations use no higher modulus in the compiled circuit and share key groups with rotations at the same top modulus. Rotations required by bootstrapping keep their original keys. The bundle fell from 8.30 GB to 6.77 GB, an 18.4% byte reduction. [Key counts and measurements](perseus-heat-scoped-keys.json)

One split session on an RTX PRO 6000 tested the smaller bundle through a Unix socket. The evaluator ran under a separate OS user and reported `has_secret: false`. All eight generated token IDs matched the plaintext reference across two public prompts. The second prompt reused the evaluator's keys. Use this experiment with public inputs.

Copy the folded plan from the bounded softmax run. The original `block_0_placement.json` has SHA-256 `b0b75bf65d31b59449099bd7d8be87b4a3a10ffc1217855e2bf77ed65c32c0f3`. Apply the patch and start the scoped evaluator. Use `client_greedy.py` with the patched plan, the folded embeddings, and `--session-positions 8` as in the split check above.

```bash
compact="$run/folded-compact-plan"
cp -a "$plan" "$compact"
patch --directory "$compact" -p1 < "$radeon_repo/results/perseus-heat-folded-compact.patch"
CUDA_VISIBLE_DEVICES=0 python -u "$radeon_repo/transformer/serve_scoped_probe.py" \
  --socket "$run/folded-compact.sock" --plan "$compact" --weights "$decode/folded/weights.bin.zip" \
  --work-dir "$run/folded-compact-server"
```

## Run the compact folded decoder across hosts

The CPU client on the Radeon devbox sent the folded checkpoint's encrypted embeddings to a separate RTX PRO 6000 host over mutual TLS. The evaluator processed 14 positions through all 12 blocks and the vocabulary head. It ran under a separate OS user and reported `has_secret: false`. All eight generated token IDs matched the plaintext reference. Both TLS peers reported matching byte counts. [Cross-host measurements](perseus-heat-folded-wan.json)

Each input frame was 1,311,052 bytes and each reply frame was 2,097,413 bytes. Warm round trips had a median of 3.00 seconds and a range of 2.70 to 3.74 seconds across 13 positions after the first. The evaluator's forward pass had a warm median of 1.11 seconds over the same positions. The two requests took 25.34 and 18.44 seconds after setup, including prefill and client-side token selection.

The client used the full 8.30 GB evaluation bundle for this cross-host check. Total setup was 29 minutes 1 second, including 24 minutes 53 seconds for the bundle send and 2 minutes 27 seconds waiting for the shared devbox lock. The second request reused the keys. The smaller key bundle above was tested in a separate same-host session. These experiments used public prompts.

Use the patched folded plan from the scoped-key experiment. Run `serve_compact_probe.py` through the encrypted bulk receiver and use the direct mutual TLS bridge for the request stream. Start the client through the bulk sender with the same plan, the folded embeddings, and `--session-positions 8`. Keep the secret key and token selection on the client. [Key transfer commands](#transfer-the-evaluation-bundle-separately) · [TLS bridge commands](#measure-the-compact-frames-over-direct-tls)

## Run the vocabulary head on the client

The evaluator runs the 12 encrypted blocks and returns the last block's encrypted activation. The client decrypts it, applies the final LayerNorm, and computes vocabulary logits with the tied embeddings it already holds. The encrypted KV cache stays on the evaluator. The compiler drops the vocabulary stage and its five bootstraps.

Five matched pairs alternated the two profiles on one RTX PRO 6000. The client and evaluator used separate OS users and communicated over a Unix socket. Each profile matched four generated tokens on each of two public prompts in every session. The evaluator reported `has_secret: false` on every session. [Measurements](perseus-heat-client-head.json)

The median of the five warm client position medians fell from 1.121 to 1.073 seconds. The session medians ranged from 1.119 to 1.130 seconds with the encrypted head and from 1.068 to 1.077 seconds with the client head. The measured evaluator forward and export time fell from 1.103 to 1.045 seconds. Exported replies remained about 2.10 MB. The median key bundle fell by 168.2 MB to 6.60 GB. These timings exclude the initial connection setup and the first position of each session.

Use the benchmark revision for both the client and evaluator commands. Apply the client head patch in the pinned Perseus checkout, after the two folded normalization patches. Use the compact folded plan from the scoped-key experiment. The folded export produces `head.npz` beside `client.npz`. [Client head patch](perseus-heat-client-head.patch)

```bash
head_source="$run/client-head-source"
git -C "$radeon_repo" worktree add --detach "$head_source" c0b8317188ca0fc189796d51b1df47de16eaf7cc
patch --directory "$perseus" -p1 < "$head_source/results/perseus-heat-client-head.patch"
CUDA_VISIBLE_DEVICES=0 python -u "$head_source/transformer/serve_hidden_probe.py" \
  --socket "$run/hidden.sock" --plan "$compact" --weights "$decode/folded/weights.bin.zip" \
  --work-dir "$run/hidden-server"
```

In the client environment, send the same public prompts as in the split check. Pass `--local-head` to select the matching response format.

```bash
printf '%s\n' '[464,3139,286,4881,318]' '[5211,345,892]' | \
  python "$head_source/transformer/client_greedy.py" --socket "$run/hidden.sock" \
  --plan "$compact" --embeddings "$decode/folded/client.npz" --local-head "$decode/folded/head.npz" \
  --work "$run/hidden-client" --session-positions 8 --tokens 4 --threads 2
```

### Screen a quadratic activation in the last block

A quadratic fit shared by all channels in a layer raised held-out perplexity from 59.55 to 111.61 when three successive late blocks used it. Fitting each channel separately and replacing only the final block gave 61.19 on the same 2,048 WikiText-2 validation tokens. Both whole-model substitutions produced non-finite logits. [Calibration settings and scores](perseus-heat-client-head.json)

The first folding check read the calibration tensor in storage order and permuted the coefficients across channels. The perplexity screen used the correctly indexed tensor. The calibration script now writes a shaped NumPy array with one row per channel and columns for the quadratic, linear, and constant terms.

On a disjoint sample of 8,192 WikiText-2 validation tokens, replacing GELU in the final block raised perplexity from 54.64 to 56.84. Top-1 next-token accuracy fell from 33.35% to 32.60%. These scores use plaintext inference. The numerical export check compares the original quadratic with its folded form separately.

The export folds an affine shift and scale into the input projection, and a sign and constant correction into the output projection. Perseus evaluates the activation as `u * u + u`. The float64 reference kept all eight token IDs after exporting the weights, with a maximum logit difference of 1.35 × 10⁻⁶ across the two public prompts. The strict compiler accepted the revised block and placed four refreshes there. The compact client-head circuit now has 74 refresh sites across its 12 blocks, compared with 75 for the same circuit with GELU. [Results](perseus-heat-monic.json)

The RTX PRO 6000 matched all 56 reference tokens across 14 public prompts in two sessions. The evaluator completed all 12 blocks for every position and reported that it had no secret key. The greatest absolute logit difference was 0.6851 in the 12-prompt session. Each initial evaluation-key bundle was 6.60 GB. These checks cover one candidate at short context lengths. [Per-prompt results](perseus-heat-monic.json)

Use the all-block folded checkpoint, the bounded decoder export, and the compact client-head plan from the preceding sections. Set `monic` to an absolute output path. Apply the [monic activation patch](perseus-heat-monic.patch) after the [client head patch](perseus-heat-client-head.patch).

```bash
mkdir -p "$monic"
python transformer/fit_quadratic_heat.py --base "$base" --checkpoint runs/frozen-heat/all.pt \
  --train-data "$data/train.parquet" --out "$monic/coefficients.npy"
PYTHONPATH="$perseus/python" python transformer/export_quadratic_heat.py \
  --weights "$decode/folded/weights.bin.zip" --configs "$decode/bounded-configs.json" \
  --coefficients "$monic/coefficients.npy" --out "$monic"

mkdir -p "$monic/plan"
for block in {0..11}; do
  cp -L "$compact/block_${block}_placement.json" "$monic/plan/"
done
cp "$compact/PLAN_CMD.txt" "$monic/plan/"
patch --directory "$monic/plan" -p1 < results/perseus-heat-monic-plan.patch
sed -i "s|^configs=.*|configs=$monic/configs.json|" "$monic/plan/PLAN_CMD.txt"
```

In the preceding client-head commands, pass `"$monic/plan"` to both processes. Give the evaluator `"$monic/weights.bin.zip"` and give the client `"$monic/head.npz"` for its local vocabulary head. Keep using the folded export's original embeddings.

## Check DESILO bootstrapping on Blackwell

DESILO FHE 2.2.0 ran single and merged CKKS bootstrapping on the same RTX PRO 6000. Both operations restored level-zero synthetic ciphertexts to level 17. The maximum absolute error after decryption was 4.71 × 10⁻⁶. The merged call refreshed two ciphertexts under one key. This isolated check uses the DESILO vector engine.

Over five synchronized GPU calls per operation after warmup, the single-call median was 84.7 ms and the range was 82.8 to 84.8 ms. The merged-call median was 85.6 ms and the range was 83.8 to 97.3 ms. Timings cover the bootstrap call and GPU synchronization. [Samples](desilo-blackwell-bootstrap.json) · [Verification program](verify-desilo-blackwell.py)

```bash
python -m pip install 'desilofhe-cu132==2.2.0' 'numpy==2.5.5'
CUDA_VISIBLE_DEVICES=0 python results/verify-desilo-blackwell.py
```

## Distill one-square feed-forward layers

The folded HEAT GPT-2 checkpoint served as the teacher. Each student trained only the input and output projections of its last one or three feed-forward layers. The GELU controls trained the same projections for the same 250 steps. Each run drew the same 128,000 training tokens and combined cross-entropy with logit distillation. The quadratic students evaluated `u * u + u` throughout training.

| Trainable feed-forward layers | GELU test perplexity | Quadratic test perplexity | Compiled refresh sites with the quadratic |
|---|---:|---:|---:|
| Last one | 40.03 | 41.42 | 74 |
| Last three | 39.89 | 44.23 | 72 |

The perplexity comparison uses 282,368 held-out WikiText-2 test tokens per checkpoint. The folded HEAT teacher scored 41.71 perplexity and its compact client-head circuit had 75 refresh sites. The packed exports each matched all eight PyTorch reference token IDs over two prompts. The maximum difference between the PyTorch and packed-reference logits was 0.00120. Both packed simulations matched the plaintext top choice at all 16 positions. [Measurements](perseus-heat-distillation.json)

Each trained quadratic checkpoint matched its plaintext reference on all 56 generated tokens from 14 public prompts. All 12 blocks ran on ciphertexts across 92 positions per checkpoint. The client and evaluator used separate OS users on one RTX PRO 6000 and communicated over a Unix socket. The evaluator reported no secret key. Each session transferred a 6.60 GB evaluation-key bundle. The maximum absolute logit difference was 1.040 for one quadratic layer and 0.393 for three. [Per-prompt results](perseus-heat-distillation.json)

Train the students from the all-block folded checkpoint with CUDA PyTorch. Use the same public WikiText-2 data and tokenization files as in the LayerNorm experiment. Set `run` and `candidate` to absolute output paths. Choose `profile=monic-1` or `profile=monic-3`.

```bash
python transformer/distill_quadratic_heat.py --base "$base" --checkpoint runs/frozen-heat/all.pt \
  --data "$data" --out "$run/distilled"
PYTHONPATH="$perseus/python" python transformer/export_quadratic_heat.py \
  --weights "$decode/folded/weights.bin.zip" --configs "$decode/bounded-configs.json" \
  --trained-projections "$run/distilled/$profile.npz" --out "$candidate"
PYTHONPATH="$perseus/python:$PWD/transformer" python results/verify-distilled-heat.py \
  --base "$base" --checkpoint runs/frozen-heat/all.pt \
  --projections "$run/distilled/$profile.npz" --candidate "$candidate"
```

Use the preceding client-head commands and the last-block placement patch for either checkpoint. For `monic-3`, also apply the [block 9](perseus-heat-monic-block9.patch) and [block 10](perseus-heat-monic-block10.patch) placement patches to the compact plan. Set the plan's `configs=` value to `"$candidate/configs.json"` and pass the new weights archive to the evaluator.

## Reconnect with resident evaluation keys

Start the hidden-state evaluator with `--resume-idle-seconds 120` and add `--reconnect-each-request` to the client command. Keep the same client process running. The first connection uploads the evaluation bundle and receives a random resume ticket. The client presents that ticket on each fresh connection and starts the next prompt at position zero. The evaluator checks the same handshake settings and binds each new prompt to an empty attention cache.

For a remote GPU, pass `-connections N` to both mutual TLS forwarders, where `N` is the number of prompt connections in the run. Keep the client-side Unix socket private and use the pinned peer certificates. This mode handles a disconnect between complete protocol frames. Each new prompt starts a fresh sequence. The evaluator releases the in-memory keys when the client ends the session or the reconnect window expires.

The trained one-quadratic checkpoint ran all 12 blocks across four independent TLS connections over TCP loopback on one RTX PRO 6000 host. The client and evaluator used separate OS users. All 16 generated IDs matched the plaintext reference. Only the first connection uploaded the 6.60 GB evaluation bundle. Each of the next three exchanged 325 request bytes and 17,900 reply bytes during setup, before sending the prompt. Median reconnect setup took 4.60 ms on loopback, with a range of 3.86 to 5.86 ms. [Wire counts and token IDs](perseus-heat-resident-keys.json)

The first cross-host direct upload was stopped during the bundle transfer at a sampled rate of 0.64 MB/s. A separate bulk-transfer attempt timed out waiting for the shared devbox compute lock before key generation. Both attempts ended before inference.

## Install evaluation keys before starting the service

Export the key request from the evaluator with the plan and weights the service will use. This command compiles the plan and exits. Send the manifest to the client. The manifest contains the circuit settings and required key shapes.

```bash
python transformer/serve_hidden_probe.py --plan "$plan" --weights "$weights" \
  --work-dir "$run/key-export" --manifest-positions 8 --export-key-manifest "$run/key-manifest.json"
```

Generate the enrollment on the client in a private directory. The command creates `client.json` with mode 0600. It contains the private FHE key and relies on local filesystem protection. Transfer only the `evaluator` subdirectory to the GPU host. That subdirectory contains the evaluation bundle and its receipt.

```bash
python transformer/heat_enrollment.py --manifest "$run/key-manifest.json" --out "$run/enrollment" --threads 2
```

Add `--enrolled-keys "$installed"` to the evaluator command and `--client-profile "$run/enrollment/client.json"` to the client command. Use the same position capacity on the client as in the manifest export. Each evaluator process verifies the installed bundle against its receipt and checks the compiled key requirements before loading keys. The first provisioning step transfers the bundle. After provisioning, the client can restart and read its profile locally while the evaluator can restart and read the matching bundle from disk. For reconnects within a process lifetime, add the resident-session flags above.

On one RTX PRO 6000, two fresh client and evaluator pairs reused the same 6.60 GB installed bundle. Both evaluators ran under a separate OS user. They reported no secret key, and the evaluator user could not read the client directory. All eight generated token IDs matched the plaintext reference. Each fresh session sent 325 setup bytes from the client and uploaded zero evaluation-key bytes. First-request setup took 20.54 and 19.07 seconds, including compilation, bundle verification, and GPU import. [Restart results](perseus-heat-enrollment.json)

## Restart the enrolled evaluator across hosts

The devbox CPU client generated a separate enrollment from the [recorded manifest](perseus-heat-enrollment-manifest.json). An encrypted file transfer installed the 6.60 GB evaluation bundle on the Blackwell host in 20 minutes 39 seconds. The client kept its decryption key on the devbox.

Two fresh evaluator processes each served three mutual TLS connections. Each connection started an empty attention cache. The six runs used two public prompts of three and five tokens. All 24 generated token IDs matched the plaintext reference across 42 encrypted positions. The evaluator reported no secret key, both TLS forwarders recorded matching application byte counts, and each connection uploaded zero evaluation-key bytes. [Measurements](perseus-heat-enrolled-wan.json)

Setup for the two fresh evaluators took 29.44 and 26.37 seconds, including compilation, bundle verification, and GPU import. The four resident reconnects took a median of 355 ms, with a range of 343 to 453 ms. After setup, the first token took a median of 13.28 seconds, with a range of 8.77 to 21.62 seconds across six prompts.

After the first token, the client took a median of 3.54 seconds per token across 18 steps, equivalent to 0.28 tokens per second. The range was 2.59 to 5.28 seconds. The median GPU forward pass was 1.05 seconds. The paired median time outside that pass was 2.50 seconds. Each step sent a 1.31 MB encrypted embedding and received a 2.10 MB encrypted activation. The client used the reply to select and encrypt the next token's embedding.

## Isolate the encrypted token selector

On one RTX PRO 6000, the compiled HEAT decoder returned the expected top logit at all six positions of one public window. The inherited CKKS CutMax selector matched two of those IDs in the ordinary run and one in the instrumented run. Scalar CutMax and the packed CPU simulator both picked all six expected IDs when given the instrumented run's decrypted logits. One instrumented selection had a one-hot L1 error above 10²⁶. [Selector measurements](perseus-heat-selector.json)

The compiled selector also missed when the same logit slots were freshly encrypted at the same level, degree, and scale. Zeroing the unused imaginary slots before fresh encryption still produced misses. The failing operation inside encrypted selection remains unknown. In the exact scalar replay, one correct top choice had a one-hot L1 error of 0.812. Feedback needs the full selection vector close to a one-hot.

The HEAT selector plan runs 56 ciphertext refreshes. The stock GPT-2 selector plan failed to compile when attached to the same HEAT forward pass. The first failing rescale had too few modulus primes left.

The standalone hybrid CKKS/TFHE selector produced 32 valid one-hots and matched 31 reference IDs. The input consisted of 16 public logit rows from folded HEAT and 16 from the fitted final-quadratic variant. The miss selected a token 0.00608 logit units below the reference. The selector took a median of 0.769 seconds across 32 synchronized calls, with a range of 0.765 to 0.814 seconds. This test begins with encrypted logit rows and ends with the selected ciphertext. Its timing excludes the transformer forward pass and autoregressive feedback. [Upstream selector](https://github.com/gladia-research-group/perseus/blob/d1728ff6c2011533f72c81d063da4c141d2e262f/python/perseus/examples/gpt2/tfhe_head.py)

To reproduce the integrated diagnostic, use the HEAT plan from the fixed-input decode example and the [HEAT export used for the compact ingress trial](perseus-heat-compact-gpu.json). Set `io` to the public first-window embeddings and `check` to the absolute path of the [probe program](verify-heat-selector.py). The diagnostic uses a local test key to compare intermediate decryptions. To reproduce the separate hybrid check, set `logits` to the combined NumPy array of the two public oracles, in the order recorded in the measurements.

```bash
STEPS_T=16 CUDA_VISIBLE_DEVICES=0 python "$check" --tokens 6 --device 0 --argmax \
  --plan "$plan" --configs "$config" --weights "$weights" --io-dir "$io"

CUDA_VISIBLE_DEVICES=0 python -m perseus.examples.gpt2.tfhe_head --mode argmax \
  --plan bootstrap_placements/gpt2_tfhe_argmax_ship_hyb512 --logits "$logits" --n 32
```

## Run the hybrid selector with evaluation keys only

The client now generates the seeded TFHE switching keys and places them in the existing evaluation bundle. The GPU runtime imports them and checks that the bundle matches the requested ring, modulus chain, plan, and key shape. The optional entry covers the default seeded parameters. Existing CKKS-only manifests still leave out the TFHE entry. The CPU test opened a 134,086,820-byte TFHE payload at the production ring degree. A smaller host test reproduced the original switch's ciphertext words after importing the same evaluation keys. [Runtime patch](perseus-tfhe-enrollment.patch)

On one RTX PRO 6000, an unprivileged evaluator imported a fresh client-generated bundle. It used 39 TFHE calls to select three tokens from synthetic public logits. The client decrypted valid one-hots for all three expected token IDs. The evaluator's attempt to decrypt a reply raised a missing-secret error. The full standalone selector bundle occupied 7.88 GB. This check covers the selector and its key boundary on one host. [Split-process measurements](perseus-tfhe-enrollment.json)

Apply the patch to Perseus at the pinned revision and rebuild the CUDA extension. Run the [split probe](verify-tfhe-enrollment.py) with `evaluator EXCHANGE PLAN` under an unprivileged user and `client EXCHANGE PLAN` as the key holder. Use a fresh shared exchange directory for each run. Give both processes access to the exchange and the `gpt2_tfhe_argmax_ship_hyb512` plan. The exchange carries the evaluator manifest, the evaluation bundle, ciphertexts, and the result report. The client holds its test decryption key in memory.

## Generate with encrypted server-side feedback

The client sends the encrypted prompt in one request. The evaluator runs the 12 folded HEAT blocks and vocabulary projection, then uses a hybrid CKKS and TFHE selector to obtain an encrypted one-hot over the vocabulary. The evaluator multiplies that selection by the public embedding table, adds the next position embedding, and feeds the result into block zero. After generating the requested number of tokens, it returns encrypted selections for the client to decrypt. The key-value cache stays encrypted in the evaluator. [Generation driver](../transformer/serve_hybrid_generate.py)

One RTX PRO 6000 returned all four expected tokens for a five-token public prompt. Separate operating-system users ran the client and evaluator over a Unix socket on the same host. The evaluator had only evaluation keys, made 26 native TFHE calls, and completed three encrypted feedback transitions. The request took 15.36 seconds from sending the encrypted prompt to receiving all four encrypted replies. The three follow-up tokens took a median of 2.07 seconds each, with a range of 1.89 to 2.13 seconds. The client generated and sent 9.02 GB of evaluation keys during the separate 52.23-second setup. This fixed-length test covers one short public prompt. [Measurements](perseus-heat-hybrid-generation.json)

Start with the unmodified block-zero placement from the bounded softmax run. Apply the TFHE enrollment patch to the CUDA build. From the Perseus checkout, set `rad` to the absolute path of this repository and `decode` to the absolute path of the bounded softmax export. Generate the selector and feedback placements from the public oracle.

```bash
export PYTHONPATH="$PWD/python" STEPS_T=16
export GPT2_SAMPLER="$PWD/bootstrap_placements/gpt2_tfhe_argmax_ship_hyb512"
plan_name=heat_folded_hybrid
plan="$PWD/bootstrap_placements/$plan_name"
graph="$decode/hybrid-graph"
cfg="$decode/bounded-configs.json"
weights="$decode/folded/weights.bin.zip"
cp -a bootstrap_placements/heat_folded_bounded "$plan"
read -ra runtime <<< "$(sed -n 's/^runtime=//p' "$plan/PLAN_CMD.txt")"
read -ra recipe <<< "$(sed -n 's/^recipe=//p' "$plan/PLAN_CMD.txt")"
switches=()
for setting in "${runtime[@]}"; do switches+=(--set "$setting"); done
python "$rad/transformer/capture_heat_selector.py" --fake --tokens 1 --argmax \
  --capture "$graph" --configs "$cfg" --weights "$weights" \
  --io-dir "$decode/oracle" "${switches[@]}"
for stage in argmax feedback; do
  env PYTHON="$(command -v python)" "${recipe[@]}" bash \
    python/perseus/examples/gpt2/make_plan.sh "$graph" "$plan_name" "$stage"
done
```

In the split test, the evaluator had read access to the plan, weights, configuration, and public reference JSON. The client had its own working directory and embedding archive. The reference JSON contains `packed_weights_sha256`, `client_embeddings_sha256`, and `cases`. Each case supplies `prompt_ids` and `greedy_ids`. For the France case, use `[464,3139,286,4881,318]` and `[262,3139,286,262]`. Supply the SHA-256 digests of the local weight and client embedding archives.

Run the evaluator and client under separate operating-system users. Give the client user permission to connect to the Unix socket. Use private work directories, and use the same plan and public reference on both sides.

```bash
driver="$rad/transformer/serve_hybrid_generate.py"
CUDA_VISIBLE_DEVICES=0 python -u "$driver" server \
  --addr "$socket" --plan "$plan" --selector-plan "$GPT2_SAMPLER" \
  --work "$server_work" --reference "$reference" --weights "$weights" --configs "$cfg"

CUDA_VISIBLE_DEVICES='' python -u "$driver" client \
  --addr "$socket" --plan "$plan" --work "$client_work" --reference "$reference" \
  --embeddings "$decode/folded/client.npz" --prompt-ids '[464,3139,286,4881,318]' \
  --tokens 4 --output "$client_work/report.json"
```

### Close the batch connection before decryption

The batch client checks the reported reply count and verifies that every encrypted frame is present. It sends `bye` and closes its socket before local decryption. Encrypted token selection and autoregressive feedback run on the evaluator. Evaluator integrity and other observable side channels still require separate review. [Lattigo application security guidance](https://github.com/tuneinsight/lattigo/blob/v6.2.0/SECURITY.md#recommendation-for-applicative-countermeasures)

### Stream encrypted replies

Apply the [encrypted reply patch](perseus-encrypted-reply-stream.patch) in the pinned Perseus checkout. Pass `--stream` to both generation commands. The client checks for streaming support before it generates the evaluation bundle.

The evaluator sends a ciphertext after each token selection. A separate sender writes those frames while the model continues computing with encrypted feedback. The client receives the frames on a separate thread and decrypts them locally. It prints one JSON line per token and writes `reply_received_seconds` in the final report. The receive times start when the client sends the prompt. The client sends one generation request and closes the session after the final response.

The [transport check](verify-encrypted-reply-stream.py) uses real CPU-generated CKKS ciphertexts and a synthetic evaluator. It checks that batch decryption starts after socket closure, including when the local consumer fails. It rejects a batch with a mismatched reply count before decryption. The streaming check decrypts the first reply while the evaluator keeps computing. All five cases produce the same four client messages. GPU generation with streaming still needs a measured run.

```bash
git -C "$perseus" apply "$rad/results/perseus-encrypted-reply-stream.patch"
PYTHONPATH="$perseus/python" python "$rad/results/verify-encrypted-reply-stream.py"
```

### Cache the public position data

Pass `--cache-positions` to the evaluator to prepare its public masks and position embeddings during setup. In the synchronized diagnostic, caching reduced the number of plaintexts the evaluator staged per follow-up token from 474 to 69.

| Position cache | Follow-up token median | Full request median |
|---|---:|---:|
| Off | 2.219 s | 14.010 s |
| Host | 1.670 s | 11.031 s |
| GPU | 1.661 s | 10.932 s |

Each mode used the benchmark patch to run five timing requests in one session for the public France prompt. Each request generated four tokens with encrypted feedback. The follow-up median uses 15 token steps. The evaluator imported fresh evaluation keys for each mode and held no client secret key. All three modes returned the expected tokens and valid one-hot selections. The request timer covers the Unix socket round trip on the GPU host. Key setup, position precompute, and client cryptography have separate timings. The regular evaluator CLI accepts one request per session.

The host cache added 6.30 seconds to setup. The GPU cache left 3.27 GB less free device memory at setup and had a similar follow-up time, so the evaluator flag uses the host cache. The modes ran sequentially on one GPU. In a separate synchronized host-cache request, the median follow-up forward pass took 1.097 seconds, selection took 0.524 seconds, and feedback took 0.057 seconds. The follow-up median is about 0.60 tokens per second for one stream. Reaching one token per second also requires reducing the forward pass. [Measurements](perseus-heat-position-cache.json)

The evaluator CLI with `--cache-positions` also returned all four expected tokens for the three-token public development prompt. It completed the request in 10.67 seconds after setup and exited cleanly.

To reproduce the timings, check out revision `813fcc3eed31512c7dac93cddb36075d9f4e5f32` and apply the [benchmark patch](perseus-heat-position-profile.patch). Start a fresh evaluator and client session per mode. Give the evaluator `--position-cache none`, `--position-cache host`, or `--position-cache device`. Use the same public fixture and send `--repeats 5` to the client. The client runs a sixth request with stage synchronization for the diagnostic.

### Fit a parallel attention and MLP block

The plaintext screen fits an affine map from each block's input to the input its MLP would receive after serial attention. The parallel version folds that map into the MLP input projection and feeds the same residual input to attention and the MLP. It uses 32 public WikiText-2 training windows for the fit and 2,048 disjoint validation tokens for scoring.

The serial model's perplexity was 64.50. It was 65.38 with the final block parallel and calibrated, 67.47 with the final three, and 236.06 with all 12. The final block retained 92.58% of the serial model's top-1 choices on that slice. The result measures plaintext quality. An encrypted run still needs a new placement plan and a measured refresh count. [Screen results](perseus-heat-parallel-screen.json)

```bash
python transformer/screen_parallel_heat.py --base "$base" \
  --checkpoint runs/frozen-heat/all.pt --data "$data" --out parallel-screen.json
```

### Export the final parallel block

Apply the [parallel block patch](perseus-heat-parallel.patch) after the folded normalization and lane mask patches. The exporter changes the final block's MLP input projection and records the parallel layer in the configuration. The packed NumPy reference and PyTorch agreed on all eight generated token IDs in two public prompts. The largest logit difference was 4.98 × 10⁻⁵.

```bash
PYTHONPATH="$perseus/python" python transformer/export_parallel_heat.py \
  --base "$base" --checkpoint runs/frozen-heat/all.pt --train-data "$data/train.parquet" \
  --weights "$weights" --configs "$cfg" --out "$decode/parallel"
```

Capture with the candidate weights and configuration using the hybrid selector recipe above. Copy only blocks 11 and 12 into the graph directory you pass to the block planner. Set `BLOCKS_ENTRY_LEVEL=24` and `BLOCKS_ENTRY_DEG=1` from the measured serial block 10 exit. Copy the new placements for blocks 11 and 12 into a copy of the full serial plan. Regenerate block 13 there with the `argmax` planner stage. Keep the existing feedback programs.

The strict compiler reported five CKKS refreshes for block 11 in each circuit. The tail and selection programs also had equal counts. On one RTX PRO 6000, both models returned 24 correct encrypted token selections across five timed requests and one synchronized diagnostic. The client held the secret key. The follow-up token medians were 1.668 seconds for serial and 1.670 seconds for parallel. The ranges overlapped. Both models used the host position cache. [Measurements](perseus-heat-parallel-device.json)

### Compare two hybrid token selectors

The upstream `gpt2_tfhe_argmax_h512` plan moves more comparisons into CKKS. It reduced the standalone selector median from 0.716 to 0.639 seconds on the same RTX PRO 6000 with CUDA graphs enabled. Both plans returned 32 valid one-hots and 31 exact argmaxes. They missed on different rows. The alternative's miss trailed the reference by 0.0291 logit units. The shipped selector's miss trailed by 0.00608. This timing covers the selector on encrypted public logits, with a local test key for decryption. [Measurements](perseus-heat-selector.json)

Use the standalone selector recipe above with `--graphs`. Run each plan once with the same 32-row logit array.

### Test the alternative selector in encrypted feedback

The comparison uses folded HEAT GPT-2 and the host position cache. Both evaluator sessions ran on one RTX PRO 6000. The client encrypted five public five-token prompts and decrypted six replies for each. The two processes used separate operating-system users. The evaluator sessions held evaluation keys and no client decryption key. The server could read the public fixture file with the reference prompts and continuations.

| Selector | Follow-up token median | Full request median | Exact continuations | Matches on the reference prefix |
|---|---:|---:|---:|---:|
| Shipped hybrid | 1.668 s | 14.346 s | 5 of 5 | 30 of 30 |
| Alternative `gpt2_tfhe_argmax_h512` | 1.554 s | 13.652 s | 4 of 5 | 26 of 27 |

Both selectors returned 30 valid one-hots. The alternative diverged once at the third generated token on one prompt. Three later tokens used a different prefix and are outside the final column. The diagnostic replay matched all six reference tokens. The cause of the timed divergence remains open. The client checked the returned one-hots for every request. The TFHE dispatch counter only records activity reported by the host and cannot count replays. [Measurements](perseus-heat-selector-feedback.json)

To reproduce the comparison, start with the working folded hybrid plan described above. Copy the full plan directory. Set `GPT2_SAMPLER` to `gpt2_tfhe_argmax_h512`, capture with the same folded weights, and regenerate only block 13 with the `argmax` planner stage. Keep the weights, prefill, and feedback circuits fixed.

From the run directory, use the [fixture generator](perseus-heat-selector-feedback-fixtures.py) to prepare `selector-reference.json` and the client embeddings. It expects `folded/weights.bin.zip` in that directory. Check out revision `813fcc3eed31512c7dac93cddb36075d9f4e5f32` and apply the [benchmark patch](perseus-heat-selector-feedback-benchmark.patch). Start one client and evaluator per selector with `--position-cache host` on the evaluator and `--tokens 6` on the client. Give the evaluator a separate `--reference` file made with `jq '{packed_weights_sha256}'`. Keep the full reference in the client-only directory. The timed requests omit the diagnostic ciphertexts.

### Screen selector precision before GPU evaluation

The packed NumPy mirror ran 20 synthetic cases at controlled logit margins of 0.01 to 0.5. The two highest logits first meet in a round with 512, 1,024, 2,048, or 4,096 comparisons. The screen also ran the same 32 public model-logit rows at three modeled noise seeds. A usable reply had both the expected token and a near-one-hot selection. [All settings and results](perseus-heat-selector-precision.json)

| CKKS cutoff and resolution | TFHE lookup inputs | Degree-7 polynomial evaluations | Usable synthetic replies | Usable model replies |
|---|---:|---:|---:|---:|
| 6,000 at 0.5, shipped | 10,237 | 18 | 61 of 80 | 94 of 96 |
| 512 at 0.5 | 1,533 | 42 | 32 of 80 | 94 of 96 |
| 1,024 at 0.1 | 3,069 | 42 | 66 of 80 | 94 of 96 |
| 2,048 at 0.1 with earlier TFHE refinement | 6,141 | 35 | 71 of 80 | 93 of 96 |

The 512-at-0.5 profile picked the correct ID in all 80 synthetic evaluations. Only 32 outputs met the one-hot tolerance needed for feedback. The 1,024-at-0.1 profile is a candidate for the next encrypted GPU run. It uses 70% fewer TFHE lookup inputs than the shipped profile and more CKKS polynomial evaluations. The screen measures simulated precision and operation counts. GPU latency and encrypted feedback parity need separate measurements.

Run the [precision screen](screen-perseus-selector-precision.py) with the pinned Perseus Python package. Add `--logits "$logits"` to each modeled-noise run to include the combined public oracle array from the standalone selector check.

```bash
python "$rad/results/screen-perseus-selector-precision.py" --output zero.json
for seed in 0 1 2; do
  python "$rad/results/screen-perseus-selector-precision.py" --noise 0.0053 \
    --seed "$seed" --output "noise-$seed.json"
done
```

For the 1,024-at-0.1 candidate, copy the shipped selector's `PLAN_CMD.txt` to an experimental selector directory. Change `sign=hybrid:6000:0.5` to `sign=hybrid:1024:0.1` and keep `fine=512`. Clear any existing `PF_SELECT_SIGN` environment setting. Capture and replan the selector using the same weights and feedback circuit as the [encrypted selector comparison](#test-the-alternative-selector-in-encrypted-feedback).

### Build the 1,024-way selector placement on CPU

The CPU recorder captured the complete folded HEAT decoder. The candidate selected the expected token at four public teacher-forced positions. The planner changed only `block_13_placement.json`. All other placement files and the runtime configuration matched the existing generation plan byte for byte.

The native strict compiler accepted the [candidate placement](perseus-heat-selector-h1024-placement.json) against the selector graph from the complete capture and the planned tail input at level 32 and degree 2. The selector exits at level 48 and degree 2. It schedules 26 CKKS refreshes and 10 TFHE lookup batches. The shipped selector schedules 15 CKKS refreshes and 13 TFHE lookup batches. The candidate trades fewer TFHE inputs for more CKKS refreshes. The check covers selector compilation and simulated decoding. Complete encrypted feedback and latency for this placement still need measurement.

To try the saved placement, start with a copy of the exact folded generation plan used in the encrypted selector comparison. Install the candidate file as `block_13_placement.json` in that copy. Start the encrypted evaluator with the copied plan and the experimental selector directory from the previous section. Use the same copied plan on the client.

The local strict compiler also accepted all 16 programs in each generation plan. The check used the runtime's recorded compiler inputs and substituted the new selector graph in the candidate. It reused the other 15 recorded graphs. With the candidate, the feedback program accepts the selector output at level 48 and degree 2. Feedback performs two CKKS refreshes and emits level 22 and degree 2, the expected entry to `block_0_feedback`. That block produces level 24 and degree 1, which fits block 1. Only the selector changed the number of CKKS refreshes. [Compiled feedback boundaries](perseus-heat-selector-feedback-compiler.json)

Use the pinned Perseus runtime to repeat the compilation through its generation driver. Set `sampler` to the experimental selector directory and `candidate` to the copied generation plan.

```bash
GPT2_SAMPLER="$sampler" STEPS_T=16 CUDA_VISIBLE_DEVICES='' \
  python -m perseus.examples.gpt2.run_generate --compile-only --prompt 5 --tokens 6 \
    --plan "$candidate" --configs "$cfg" --weights "$weights" --io-dir "$io" --stc-cache 64
```
