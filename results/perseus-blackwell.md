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

One client owns each evaluator session. At the start of each later request, the evaluator stages the position-zero plaintexts and supplies zeroes as inputs to the attention cache. Position zero writes the cache that later positions read. The compiled programs and evaluation keys stay loaded for the connection. Starting a new connection requires a new evaluator session and key exchange. [Client](../transformer/client_greedy.py) · [Session evaluator](../transformer/serve_greedy.py)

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

Give the client its own copy of the HEAT `client.npz` archive and plan directory. Pass those paths to `client_greedy.py`. The client generates and retains the secret key in its process. Full HEAT inference across two physical machines remains unverified.
