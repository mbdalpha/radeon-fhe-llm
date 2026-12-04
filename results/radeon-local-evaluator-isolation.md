# Isolate the local evaluator process

The NixOS launcher runs the evaluator in its own user, mount, PID, and network namespaces. The evaluator receives the existing pipe handles. It sees a read-only public bundle at `/public`, a read-only Nix store, private writable scratch at `/scratch`, and its own process view. The runner clears the inherited environment and drops capabilities before starting the evaluator. [Namespace setup](https://man7.org/linux/man-pages/man1/unshare.1.html) · [Root mount change](https://man7.org/linux/man-pages/man2/pivot_root.2.html) · [Privilege settings](https://man7.org/linux/man-pages/man1/setpriv.1.html)

The CPU transport check ran the real CKKS wire test with the client outside the namespaces and the evaluator inside. The client generated fresh keys and decrypted the expected three replies. The other cases rejected a failed evaluator exit, extra reply data, and a short stream. Each case ran three times. The evaluator also checked that the client PID and private file and environment markers were absent. [Measurements](radeon-local-evaluator-isolation.json)

The render-node check exposed just the requested DRM device node and read-only sysfs paths. Encrypted generation on the GPU inside this sandbox still needs a device run. The local process boundary leaves cryptographic review and traffic metadata as separate questions.

## Reproduce the CPU transport check

Prepare the [autonomous evaluator](radeon-encrypted-vocab.md#check-full-model-autonomous-generation), its module file, and the OpenCL loader. Use the recipe's `run` directory outside the public bundle.

```bash
go -C "$evaluator/ckks" test -c -p 1 -modfile "$run/evaluator.mod" -o "$run/wire.test" .
bash results/check-radeon-evaluator-isolation.sh "$run/wire.test" "$run"
```

The wrapper prints the directory that holds the boundary and transport logs.

## Use the launcher with a staged evaluator

Place the built evaluator, public model weights, and public head in a dedicated directory. Refer to that bundle as `/public` inside the evaluator. Put evaluator cache and evaluation-key mapping paths under `/scratch`. Set evaluator configuration inside the launch command. Use the resulting launcher with `-evaluator-launcher` on an autonomous client.

For the render-node path, set `RADEON_SANDBOX_RENDER_NODE` to the DRM render device before calling the sandbox. The command must use an executable inside the public bundle or a Nix store path.

```bash
bash results/radeon-local-evaluator-sandbox.sh "$bundle" "$run" -- "$bash_in_store" /public/start-evaluator.sh
```
