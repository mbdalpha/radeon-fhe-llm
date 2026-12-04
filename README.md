# Radeon FHE language-model experiments

This research project adapts the 405M-parameter FHE-SSM checkpoint to run on encrypted inputs with an AMD Radeon GPU. OpenCL evaluates packed CKKS matrix products on the RX 5700 XT. An experimental backend also runs key-switch products during ciphertext refresh on the Radeon. Lattigo handles decomposition and nonlinear arithmetic on the host. The full model has 24 recurrent blocks. [Checkpoint and architecture](https://github.com/xelananv/fhe-ssm/blob/e9a0662938b5fdc73299bd0eae9b513c385ab3e9/docs/ARCHITECTURE.md)

## Status

- [x] Run a learned projection and a complete recurrent time-mix branch on encrypted checkpoint activations.
- [x] Chain two complete blocks and carry encrypted state across two tokens.
- [x] Check the Radeon forward NTT against Lattigo on ciphertext decompositions and rotations.
- [x] Export all 24 blocks with layer-specific RMS normalization.
- [x] Run a two-block encrypted prefix with a separate evaluator and a client-held secret key.
- [x] Verify a full 24-block encrypted prediction with the vocabulary head on the client.
- [x] Verify that the evaluator carries encrypted state across separate requests through two trained blocks.
- [x] Measure two full encrypted replies with Radeon key switching during refresh. [Radeon refresh results](results/radeon-5700xt.md#full-tuned-generation-with-radeon-key-switching)
- [x] Generate two tokens through all 24 blocks with encrypted recurrent state between requests, including with the tuned checkpoint. [Tuned results](results/radeon-5700xt.md#full-tuned-encrypted-generation)
- [x] Run the 12-block normalization adaptation through the full checkpoint with 35 ciphertext refreshes per reply. [Measured comparison](results/radeon-5700xt.md#measure-the-full-12-block-adaptation)
- [x] Generate both reference tokens through all 24 blocks with factored refresh on the RX 5700 XT. [Full factored measurements](results/radeon-5700xt.md#measure-factored-refresh-over-the-full-adapted-checkpoint)
- [x] Measure Radeon modulus conversion inside a complete CKKS refresh on trained activations. [Matched refresh measurements](results/radeon-resident-moddown-refresh.md)
- [x] Match four full-model replies through encrypted state renewal with Radeon modulus conversion. [Full-model measurements](results/radeon-resident-moddown-refresh.md#full-model-generation)
- [x] Reuse the modulus-raise transform and combine the sparse-to-dense key digits. Verify the change through complete Radeon refreshes on trained ciphertexts. [Matched full-degree measurements](results/radeon-modup.md#compare-complete-radeon-refreshes)
- [x] Measure held-out block error when refitting channel projections with fewer rotations. [Sparsity screen](results/radeon-sparse-channel-refit.md)
- [x] Verify a 32-position scan through encrypted state renewal on the Radeon. [Trained-block measurements](results/radeon-scan-balancing-cpu.md#check-a-trained-time-branch-on-the-radeon)
- [x] Verify one trained time branch saves and renews its encrypted state at staggered positions on the Radeon. [Staggered branch measurements](results/radeon-scan-balancing-cpu.md#verify-staggered-renewal-on-the-radeon)
- [x] Refresh two trained activations together on the RX 5700 XT at full ring degree and check every physical slot in both outputs. [Matched paired-refresh measurements](results/radeon-paired-prefill-refresh.md#measure-the-original-layout-on-radeon)
- [x] Correct the out-of-range normalization in the isolated block-6 Radeon test. The wider range matches all four full-model plaintext replies and all 4,096 checked hidden values in the single-block encrypted test. [Normalization results](results/radeon-wider-normalization.json)
- [x] Match all four plaintext replies on one public prompt through the first full-model state renewal with the wider normalization ranges. [Full Radeon run](results/radeon-5700xt.md#verify-full-model-state-renewal-with-wider-normalization)
- [x] Feed an encrypted selection from eight public candidates into a trained Radeon recurrent block and verify both positions. [Encrypted feedback test](results/radeon-encrypted-vocab.md#feed-the-encrypted-embedding-into-the-trained-recurrent-block)
- [x] Select from all 50,277 encrypted scores on Radeon and produce both an encrypted embedding and a compact reply for one trained score fixture. [Full-vocabulary device result](results/radeon-encrypted-vocab.md#produce-feedback-and-a-compact-reply-from-all-encrypted-scores)
- [x] Project a trained hidden activation, select from the full encrypted vocabulary, and feed the encrypted embedding into the trained first block. [Combined Radeon device result](results/radeon-encrypted-vocab.md#connect-the-encrypted-vocabulary-to-the-recurrent-block)
- [x] Run two encrypted candidate-score requests through a separate evaluator and decode compact replies with a client-held key. [Split selection test](results/radeon-encrypted-vocab.md#send-two-encrypted-score-requests-to-a-separate-evaluator)
- [x] Match two full-model tokens from one encrypted request on the RX 5700 XT, with token selection and feedback inside the evaluator. [Full-model autonomous run](results/radeon-encrypted-vocab.md#check-full-model-autonomous-generation)
- [x] Reproduce the pinned modulus checks from the evaluator's parameter report. [Parameter check](results/radeon-5700xt.md#reproduce-the-modulus-check)
- [ ] Complete the security estimates and independently review the private-prompt protocol.

The default 32,768-degree bootstrap parameters exceed the published modulus limit at the 128-bit target for their secret distribution. Use public inputs for reproduction. [Measured results and parameter comparison](results/radeon-5700xt.md)

A separate Blackwell experiment ran a 12-block GPT-2 HEAT checkpoint on encrypted prompts from the Radeon devbox. The client matched all eight reference tokens and retained its secret key locally. [Cross-host results](results/perseus-blackwell.md#run-the-compact-folded-decoder-across-hosts)

The RX 5700 XT returned four reference tokens across two repeats of the public prompt in one full-model autonomous session. It enrolled evaluation keys once. [Device results and reproduction](results/radeon-autonomous-session-reuse.md)

A two-block Radeon pilot streamed evaluation keys into their file-backed mappings. The two modes matched every checked hidden value. The pilot recorded lower evaluator memory during startup. Both modes ran once in fixed order during shared storage load. The patch applies to the lookahead evaluator and enables streaming with `RADEON_STREAM_MAPPED_KEYS=1` when both key components are file-backed. [Measurements](results/radeon-streamed-mapped-keys.json), [experimental patch](results/radeon-streamed-mapped-keys.patch), [lookahead build](results/radeon-encrypted-vocab.md#check-full-model-autonomous-generation)

An optional autonomous enrollment format packs each CKKS coefficient to its modulus width. Reduced-ring tests recovered the exact keys and completed encrypted sessions. The full-model byte calculation saves 1.67 GB per enrollment. [Codec checks and byte budget](results/radeon-packed-key-wire.md)

A second two-block pilot reused encoded public projections on the second encrypted frame. Both runs matched the reference outputs. Apply the cache patch to the lookahead build. Set `RADEON_PREFETCH_PROJECTIONS=1` and point `RADEON_PROJECTION_CACHE_DIR` at a writable directory. The first frame creates the archives. The run used one session per mode in fixed order. [Measurements](results/radeon-cached-lookahead.json), [cache patch](results/radeon-cached-lookahead.patch)

A Radeon component test reused encoded public embedding weights for encrypted token feedback. A separate warm-cache test shared the CPU modulus-down across rotated projection groups. Both tests checked the embedding against the trained head. [Feedback measurements and reproduction](results/radeon-vocabulary-feedback.md)

An optional projection patch writes hoisted rotations into the upload buffer directly. A reduced-ring CPU check matched every coefficient and measured lower total allocation. An earlier trained Radeon channel check verified the path with CPU rotations. The optional GPU decomposition path is still queued for testing. [Rotation upload checks and byte counts](results/radeon-direct-rotation-upload.md)

The four-candidate selector completed its fold schedule on the RX 5700 XT. The test timed out during the next-block feedback refresh. The selected token and feedback accuracy remain unverified. [Recorded refresh and fold counts](results/radeon-four-candidate-incomplete.json)

The [tail adapter screen](results/radeon-tail-adapter.md) tests whether an affine or quadratic readout can replace late recurrent blocks while preserving held-out next-token quality.

## Reproduce the two-block check

Use Linux with a working OpenCL ICD, a C compiler, Go 1.24 or newer, and Python 3.12. The commands below use the Mesa Rusticl AMD driver.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'numpy==1.26.4' 'tokenizers==0.22.2'
bash pretrained/fetch.sh

mkdir -p artifacts
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python pretrained/export_block.py \
  --layers 2 --out pretrained/work/pbd430a-chain.bin

export RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=13GiB
go -C ckks build -p 2 -o radeon-ckks .
ckks/radeon-ckks -block pretrained/work/pbd430a-chain.bin \
  -block pretrained/work/pbd430a-chain-01.bin -count 2 \
  -report artifacts/two-block-two-token.json
```

If the OpenCL loader is outside the compiler's library path, set `CGO_LDFLAGS` to include its library directory. Set `OCL_ICD_VENDORS` if the installation keeps the Rusticl ICD outside the system directory. The test takes several minutes and generates its keys on each run.

## Reproduce the separate evaluator check

Export weights into a separate directory and pass them to the same verifier with `-model`. The client sends evaluation keys and encrypted embeddings over pipes to a local evaluator subprocess. The evaluator loads weights-only `RCW1` files and returns ciphertexts. The client keeps the secret key and reference activations in its own process and checks the final hidden vectors. This is a fixed-prefix local experiment.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python pretrained/export_block.py \
  --layers 2 --out pretrained/work/pbd430a-chain.bin --model-dir pretrained/work/model

ckks/radeon-ckks -block pretrained/work/pbd430a-chain.bin \
  -block pretrained/work/pbd430a-chain-01.bin -count 2 \
  -model pretrained/work/model/pbd430a-chain.bin \
  -model pretrained/work/model/pbd430a-chain-01.bin \
  -report artifacts/two-process-two-block.json
```

## Verify a full-depth next-token prediction

Export the 24 blocks and the vocabulary head. The client uses the first and last reference fixtures. The evaluator subprocess receives only the weights-only blocks and the encrypted request.

```bash
mkdir -p pretrained/work/full artifacts
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python pretrained/export_block.py \
  --layers 24 --out pretrained/work/full/pbd430a-block.bin \
  --model-dir pretrained/work/full-model --head-out pretrained/work/full/client-head.bin

model=pretrained/work/full-model
blocks=(-model "$model/pbd430a-block.bin")
for i in $(seq -w 1 23); do blocks+=(-model "$model/pbd430a-block-$i.bin"); done

ckks/radeon-ckks "${blocks[@]}" -count 1 \
  -block pretrained/work/full/pbd430a-block.bin \
  -block pretrained/work/full/pbd430a-block-23.bin \
  -head pretrained/work/full/client-head.bin \
  -report artifacts/full-depth-prediction.json
```

The client checks the decrypted hidden vector and uses the head to predict one token. The final fixture's JSON file supplies the expected token ID. Keep the fixtures and the head on the client.

## Generate from encrypted prompt embeddings

Use the 24 weights-only blocks and client head from the previous section. Use public prompts with the current parameters. Send UTF-8 text to the local client on standard input. The client tokenizes the prompt and writes the generated text to standard output as replies arrive.

```bash
printf '%s' 'The' | .venv/bin/python pretrained/generate_text.py \
  --head pretrained/work/full/client-head.bin --model-dir pretrained/work/full-model --tokens 2
```

Use `--block-log-n 16` for the larger ring profile. To use a separate evaluator, replace `--model-dir` with `--evaluator-launcher ./remote-evaluator` and match the evaluator's profile.

To inspect token IDs and logit margins, pass a JSON array of checkpoint token IDs to the Go client. The client embeds the prompt, decrypts each reply, and selects the next token. It sends a new encrypted embedding to the same evaluator, which retains the encrypted recurrent state between requests.

```bash
printf '%s\n' '[510]' | ckks/radeon-ckks "${blocks[@]}" \
  -head pretrained/work/full/client-head.bin -generate 2
```

The Go client writes one JSON record per generated token. The evaluator writes progress to standard error.

For the experimental 64-step paired projection, add `--wide-channel-packing` to the Python text client or `-wide-channel-packing` to the Go client. The option also works with the Go client's split verification command. The client sends extra evaluation keys scoped to the paired projection's CKKS modulus level. The evaluator chooses the packing from the keys it receives and prints its choice on standard error. Ring profiles must still match. [Packing experiment](results/radeon-5700xt.md#packing-the-paired-input-projections)

### Export the wider normalization ranges

The [calibration file](results/radeon-wider-normalization-ranges.json) pins the coefficients and intervals used in the [block-6 check](results/radeon-wider-normalization.json). The exporter rewrites normalization records and preserves the learned weights and CKKS level budget.

Start with the complete [12-block adaptation export](results/radeon-5700xt.md#measure-the-full-12-block-adaptation), including `fits.json`. Set `adapted` to its directory and set `wider` to a new directory.

```bash
python3 results/export_wider_normalization.py "$adapted" \
	results/radeon-wider-normalization-ranges.json "$wider"
```

Use the weights, fits, and client head from `$wider` with the factored evaluator. For the four-reply renewal check, use the public prompt and reference tokens in the verified report. [Reproduction steps](results/radeon-5700xt.md#verify-full-model-state-renewal-with-wider-normalization)

## Run the evaluator on another machine

Pass `-evaluator-launcher` to run a separate evaluator. The client starts the executable directly and exchanges evaluation keys and ciphertexts over standard input and output. The client retains the prompt token IDs and secret key.

The autonomous evaluator uses its own public copy of the vocabulary head. The [local namespace check](results/radeon-local-evaluator-isolation.md) exercises the CKKS transport with the client outside the evaluator sandbox.

On the evaluator host, save this script as `/srv/radeon/evaluate`. Set the model and binary paths to match your installation. Keep the evaluator's standard output reserved for the binary protocol.

```sh
#!/bin/sh
set -eu
model=/srv/radeon/full-model
set -- -evaluate -block-log-n 16 -gpu 'RX 5700 XT' -model "$model/pbd430a-block.bin"
for i in $(seq -w 1 23); do set -- "$@" -model "$model/pbd430a-block-$i.bin"; done
export RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=15GiB
exec /srv/radeon/radeon-ckks "$@"
```

Save this script as `remote-evaluator` in the client's working directory. Replace the example hostname and make both scripts executable. The client closes the launcher when generation ends.

```sh
#!/bin/sh
exec ssh -T -o BatchMode=yes evaluator.example.net /srv/radeon/evaluate
```

Use the same profile on both hosts.

```bash
printf '%s\n' '[510]' | ckks/radeon-ckks -block-log-n 16 \
  -evaluator-launcher ./remote-evaluator \
  -head pretrained/work/full/client-head.bin -generate 2
```

A local two-process check exercised the launcher with a separately built evaluator and the first two trained blocks at ring degree 65,536. Both replies matched all 2,048 reference values. The test launcher starts the evaluator directly. The SSH example uses the same standard input and output contract. [Separate evaluator check](results/radeon-5700xt.md#separate-evaluator-process)

### Privacy boundary

Use the prototype with public prompts and a trusted launcher. The client keeps decrypted hidden states and token choices local. The evaluator can observe the prompt length, the number of replies, the model it runs, and the timing.

The ciphertext reader checks the session's component count, modulus count, ring degree, and slot layout before accepting a frame. Evaluation key setup uses Lattigo's key reader and assumes a trusted client. The evaluator is expected to follow the circuit.

In autonomous generation, the client sends the encrypted prompt, closes the evaluator's input, and waits for a successful evaluator exit before decrypting replies. The result of client decryption and validation stays on the client. The signed-bit transport passed a CPU test with the evaluator in a separate namespace. [Signed-bit wire test](results/radeon-local-evaluator-isolation.md#reproduce-the-cpu-transport-check)

In interactive split generation, the client decrypts each reply, selects a token, and encrypts the next embedding. It closes the session if decoding or token selection fails. For the final reply it closes the input and waits for the evaluator to exit successfully before decrypting.

Private-prompt use still requires independent cryptographic and protocol review. The review needs to cover evaluation integrity and any client feedback an evaluator can observe after supplying a ciphertext. [Security of approximate homomorphic encryption](https://eprint.iacr.org/2020/1533)

The [Radeon vocabulary projection study](results/radeon-encrypted-vocab.md) checks the greedy head algebra and estimates the packing work for moving token selection into the evaluator.

## Experimental 65,536-degree profile

The block circuit uses ring degree 32,768 by default. Pass `-block-log-n 16` to select the experimental 65,536-degree profile for `-block`, `-normalization`, `-model`, or `-generate` runs. The client passes the selected value to its evaluator subprocess.

```bash
printf '%s\n' '[510]' | ckks/radeon-ckks -block-log-n 16 "${blocks[@]}" \
  -head pretrained/work/full/client-head.bin -generate 2
```

Set `RADEON_BLOCK_LOG_N=16` to run the two-request session test with this profile. The client and the evaluator subprocess both use it.

The larger profile restored the full modulus chain during refresh of a trained activation. One trained block passed a one-token check with a 15 GiB Go memory target. A two-request test carried encrypted state through two trained blocks. A local build with this profile generated two tokens through all 24 blocks and matched the native checkpoint at each step.

The larger profile's moduli fall below the published limits for its ring degree and secret weights at the 128-bit target. Use public inputs with either profile. [Measured results and parameter comparison](results/radeon-5700xt.md)

## Verify the Radeon NTT

Use the same fixtures to verify the GPU NTT against Lattigo. The `-gpu-ntt` option enables the experimental device transforms in the block verifier.

```bash
RADEON_TEST_GPU='RX 5700 XT' RADEON_BLOCK_FIXTURE="$PWD/pretrained/work/pbd430a-chain.bin" \
  go -C ckks test -p 2 -parallel 1 -v -count=1 -run '^TestRadeonDecomposition$' .
```

## Fine-tune the polynomial checkpoint

The trainer uses PyTorch, NumPy, Tokenizers, and Datasets. It scores assistant replies on a separate chat split and checks language-model loss on a fixed WikiText-103 test slice. `--text-replay-every 4` uses a batch from the WikiText training split every fourth step. The trainer excludes rows whose first user prompt matches a held-out prompt after case and whitespace normalization. It writes the fitted weights, their digest, and the evaluation metrics together. [SmolTalk data](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) · [WikiText data](https://huggingface.co/datasets/Salesforce/wikitext)

Pass `--instruction-mix smoltalk2` to alternate between the Tülu 3 instruction-following and OpenHermes subsets of SmolTalk2. This changes the training data and keeps the same model circuit and evaluation splits. [SmolTalk2 data](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) · [Tülu 3 source](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) · [OpenHermes source](https://huggingface.co/datasets/teknium/OpenHermes-2.5)

```bash
bash pretrained/fetch.sh
python pretrained/finetune.py --out pretrained/work/candidate
python pretrained/export_block.py --candidate pretrained/work/candidate \
  --layers 24 --out pretrained/work/candidate-reference/pbd430a-block.bin \
  --model-dir pretrained/work/candidate-model --head-out pretrained/work/candidate-reference/client-head.bin
```

Run the encrypted block and generation checks with the candidate fixtures before using the candidate checkpoint.

The experimental 14-prime run uses variance polynomials fitted to all 24 exported blocks. To reproduce the calibration, point the fitter at the export's reference directory.

```bash
python pretrained/fit_variance_normalization.py --fixtures pretrained/work/candidate-reference \
  > pretrained/work/candidate-reference/variance-fits.json
```

The JSON contains one row per normalization site and records the sampled relative approximation error. Regenerate it after exporting a different checkpoint. [Tuned encrypted run](results/radeon-5700xt.md#full-tuned-encrypted-generation)

## Sources

The model checkpoint, tokenizer, and calibration corpus are downloaded from their pinned upstream sources. The vendored Khronos OpenCL headers retain their Apache-2.0 notices. [OpenCL-Headers revision](https://github.com/KhronosGroup/OpenCL-Headers/tree/8a97ebc88daa3495d6f57ec10bb515224400186f) · [Khronos license](ckks/include/CL/LICENSE) · [Lattigo](https://github.com/tuneinsight/lattigo/tree/v6.2.0)

The circuit uses layer-specific normalization ranges and selective refresh. The separate first-layer projection experiment tests whether an output-space PCA basis can reduce server-side rotations with acceptable token fidelity. [Bel-0 design](https://bel.belfortlabs.com/about/five-challenges) · [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
