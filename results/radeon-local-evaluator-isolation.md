# Isolate the local evaluator process

The NixOS launcher runs the evaluator in its own user, mount, PID, and network namespaces. The evaluator receives the existing pipe handles. It sees a read-only public bundle at `/public`, a read-only Nix store, private writable scratch at `/scratch`, and its own process view. The runner clears the inherited environment and drops capabilities before starting the evaluator. [Namespace setup](https://man7.org/linux/man-pages/man1/unshare.1.html) · [Root mount change](https://man7.org/linux/man-pages/man2/pivot_root.2.html) · [Privilege settings](https://man7.org/linux/man-pages/man1/setpriv.1.html)

The CPU transport check ran the real CKKS wire test with the client outside the namespaces and the evaluator inside. The client generated fresh keys and decrypted the expected three replies. The other cases rejected a failed evaluator exit, extra reply data, and a short stream. Each case ran three times. The evaluator also checked that the client PID and private file and environment markers were absent. [Measurements](radeon-local-evaluator-isolation.json)

The signed-bit transport check also ran three fresh-key trials with the evaluator inside the namespaces. The isolated worker received encrypted test masks and returned four fixed-size ciphertext frames in each trial. The client decoded the three unambiguous frames and withheld all tokens when it included the ambiguous fourth frame in the batch. Each worker launch checked for the client process, private file, environment marker, and network namespace before the wire test ran. Client-side checks also rejected five malformed transport cases. [Signed-bit trial evidence](radeon-local-evaluator-isolation.json)

The render-node check exposed just the requested DRM device node and read-only sysfs paths. One sandbox launch on the RX 5700 XT ran 784 heartbeat kernels and checked each readback. The original host wrapper stayed in its cleanup wait until the heartbeat received `SIGTERM` directly. The bounded wrapper now starts and reaps the heartbeat inside the namespace. Valid and invalid readback controls exercised both exit paths with a substitute worker. The full isolated encrypted-generation run remains pending. [OpenCL probe and lifecycle controls](radeon-local-evaluator-isolation.json)

## Reproduce the CPU transport check

Prepare the [autonomous evaluator](radeon-encrypted-vocab.md#check-full-model-autonomous-generation), its module file, and the OpenCL loader. Use the recipe's `run` directory outside the public bundle.

```bash
go -C "$evaluator/ckks" test -c -p 1 -modfile "$run/evaluator.mod" -o "$run/wire.test" .
bash results/check-radeon-evaluator-isolation.sh "$run/wire.test" "$run"
```

To test signed-bit replies, prepare the [signed-bit evaluator build](radeon-signed-bit-live-stages.md) before compiling the test binary. Pass `signed-bit` as the third argument.

Both wire tests use synthetic ciphertext fixtures. The wrapper prints the directory that holds the boundary and transport logs.

## Check OpenCL inside the evaluator namespace

Build the [heartbeat probe](radeon-5700xt.md#reproduce-full-tuned-generation-with-radeon-key-switching) as `heartbeat` in the public bundle. Set `vendor_dir` to the directory that contains `rusticl.icd`. The wrapper checks the first GPU readback, then stops the heartbeat before returning.

```bash
RADEON_SANDBOX_RENDER_NODE=/dev/dri/renderD128 \
	bash results/check-radeon-evaluator-opencl.sh "$bundle" "$run" "$vendor_dir"
```

## Use the launcher with a staged evaluator

Place the built evaluator, public model weights, and public head in a dedicated directory. Refer to that bundle as `/public` inside the evaluator. Put evaluator cache and evaluation-key mapping paths under `/scratch`. Set evaluator configuration inside the launch command. Use the resulting launcher with `-evaluator-launcher` on an autonomous client.

For the render-node path, set `RADEON_SANDBOX_RENDER_NODE` to the DRM render device before calling the sandbox. The command must use an executable inside the public bundle or a Nix store path.

```bash
bash results/radeon-local-evaluator-sandbox.sh "$bundle" "$run" -- "$bash_in_store" /public/start-evaluator.sh
```

## Verify the isolated worker during generation

Copy [the worker check](radeon-isolated-worker.sh) to `worker.sh` in the bundle. Create a test file named `read-only-marker` in the bundle and a separate client marker outside it. Give the check the host PID of the client, the absolute client marker path, the client's network namespace link, and a Nix store path to `readlink`. The check records the namespace boundary on standard error before it executes the evaluator. Standard output carries the encrypted reply stream.

```bash
RADEON_SANDBOX_RENDER_NODE=/dev/dri/renderD128 \
	bash results/radeon-local-evaluator-sandbox.sh "$bundle" "$run" -- \
	"$bash_in_store" /public/worker.sh \
	"$client_pid" "$client_marker" "$client_net_ns" "$readlink_in_store" -- \
	"$bash_in_store" /public/start-evaluator.sh
```

Use the [public autonomous workload](radeon-encrypted-vocab.md#check-full-model-autonomous-generation) with two replies. Set `RADEON_TRACE_ENCRYPTED_FEEDBACK=1` inside `start-evaluator.sh`. Save the client replies and shared diagnostics, then run the verifier.

```bash
python results/verify-radeon-isolated-generation.py \
	--oracle "$oracle" --fits "$fits" \
	--trace "$run/evaluator.log" --replies "$run/client-replies.jsonl"
```

The worker passed in the real namespace with a substitute wire payload and rejected controls that exposed a client PID, client file, or shared network namespace. The verifier accepted the worker's boundary record attached to the archived Radeon trace as a control. It rejected missing, late, and duplicate boundary records, a wrong token, and a wrong GPU conversion count. The isolated full-model run remains pending.

## Profile streamed replies with an isolated evaluator

Add `--isolate-evaluator /dev/dri/renderD128` to the [two-reply profiling command](radeon-signed-bit-live-stages.md#verify-and-profile-two-streamed-replies-on-the-radeon). Set `OCL_ICD_VENDORS` to the Nix-store directory containing `rusticl.icd`. The runner exposes the checked model files, vocabulary head, normalization fits, and evaluator executable in a read-only bundle. It keeps the client marker outside the bundle and stores key mappings in the evaluator's writable scratch. The client receives the encrypted replies over the existing pipes.

The runner checks that the worker recorded the namespace boundary before enrollment. Its memory sampler follows the nested evaluator process. Pass the same isolation option to `--verify-progress` when checking an interrupted run. A local probe verified the actual namespace boundary and pipe transport. A second check combined the real worker record with synthetic replies and model traces. It rejected missing, late, and duplicate boundary records. Trained encrypted inference in this configuration remains queued. [Probe and replay results](radeon-profiled-generation-smoke.json)
