# Inspect signed-bit replies on the client

The paired Radeon run completed all four encrypted selections before the client rejected the third radix-256 reply. The rejected ciphertext was unavailable for diagnosis. The signed-bit retry can capture the projected scores, both mask lanes, and the reply immediately before the ring switch. The regular response carries the switched reply. [Prior execution trace](radeon-autonomous-paired-renewal-rejection.json)

The evaluator writes ciphertexts to the local capture file. The client reads and decrypts the capture after it has consumed the reply stream and reaped the evaluator. For each reply it reports the projected winner and runner-up, the mask winner and weight, and the signed-bit decoding outcome reconstructed from the mask, before the ring switch, and after the ring switch. It also reports the maximum error introduced by the signed-bit projection and the ring switch. Diagnostic runs require the entire batch to pass before releasing tokens.

The CPU harness ran the production signed-bit packing and ring-switch functions at reduced ring degrees. The client recognized a winner with a small runner-up weight, exposed a deliberately different mask winner, and identified a substituted invalid reply at the output boundary. The last case released zero token records. The existing radix-256 stage reader passed the same test invocation. These tests use constructed scores and masks.

The signed-bit wire test passed three fresh-key trials with the evaluator isolated from the client's process, files, environment, and network namespace. The live stage diagnostics are a separate local test that uses a shared file for ciphertext capture. [Namespace test and reproduction](radeon-local-evaluator-isolation.md#reproduce-the-cpu-transport-check)

## Prepare the instrumented evaluator

Start from the [paired evaluator with the two-refresh precision selector](radeon-paired-prefill-refresh.md#verify-paired-renewal-during-full-autonomous-generation). Include the [live stage diagnostic patch](radeon-autonomous-live-stages.patch) from the autonomous recipe. Apply the nonoverlapping signed-bit session files first. The integration patch supplies the overlapping selector, capture, and client changes.

```bash
git -C "$evaluator" apply \
	--exclude=ckks/autonomous_selector.go \
	--exclude=ckks/encrypted_generation.go \
	--exclude=ckks/generate_autonomous.go \
	"$patches/radeon-signed-bit-session.patch"
git -C "$evaluator" apply "$patches/radeon-signed-bit-live-stages.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v -modfile "$modfile" \
	-run '^(TestAutonomousStageSnapshots|TestSignedBitLiveStages|TestSignedBitReplyAcrossProcesses|TestSignedBitEnrollmentKeepsWireSize)$' .
```

For a local diagnostic run with public inputs, create a private capture file. Leave the legacy shadow-reply flag unset and add `-signed-bit-reply` to the autonomous client command. The client writes stage summaries to its own standard error.

```bash
unset RADEON_TEST_AUTONOMOUS_SHADOW_FILE
export RADEON_TEST_AUTONOMOUS_STAGE_FILE="$run/encrypted-stages.bin"
(umask 077; : > "$RADEON_TEST_AUTONOMOUS_STAGE_FILE")
```

### Verify an interrupted batch

Use the evaluator log to verify completed work up to an interruption. At least one selector must have finished. The verifier checks block order, refresh counts, saved checkpoints, and encrypted feedback fingerprints. It counts only completed block evaluations and records any unfinished reply separately. Client token parity requires the client reply records.

```bash
python3 "$patches/verify-radeon-autonomous-renewal.py" \
	--oracle "$oracle" --fits "$fits" --trace "$run/evaluator.log" \
	--paired --selector-tail packed-shallow --trace-prefix
```

The four-reply signed-bit run reached its four-hour timeout on the RX 5700 XT. The verifier confirmed 89 of 120 scheduled block evaluations, two completed selections, and two encrypted handoffs. The third reply reached block 17 of 24. The client batch stayed empty. The run stopped before paired renewal for the fourth reply. [Terminal trace summary](radeon-signed-bit-batch-timeout.json)

## Emit tokens as their ciphertexts arrive

The optional [client patch](radeon-client-reply-stream.patch) applies after the live-stages patch. Unset both diagnostic capture variables and add `-stream-replies` to an `-autonomous -generate` client command. Either reply format can use the flag. The evaluator sends the same encrypted frames. The client decrypts each reply locally and writes its token ID as a JSON line on standard output.

Streaming can release a prefix before the request succeeds. Check the client exit status to confirm completion. A client-side decode or output error suppresses later tokens while the client finishes reading the encrypted transport. Default batch delivery still withholds output until the evaluator has exited successfully and all replies have decoded.

In three fresh-key runs at ring degree 1,024, the client emitted a token in each reply format before the next ciphertext arrived or the pipe closed. The tests also exercised an ambiguous reply followed by a valid one, truncation, trailing data, and an unsuccessful evaluator exit in both delivery modes. The full evaluator CLI and live Radeon streaming still await verification. [Client test evidence](radeon-client-reply-stream.json)

```bash
git -C "$evaluator" apply "$patches/radeon-client-reply-stream.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=3 -v -modfile "$modfile" \
	-run '^Test(AutonomousStreamsBeforeEvaluatorFinishes|AutonomousStreamControls|AutonomousStreamFlag)$' .
```

Apply the [reply drain patch](radeon-client-reply-drain.patch) after the client patch to keep local output from blocking the encrypted pipe. The reader can buffer all 32 replies allowed by the request. The client decrypts and writes each JSON record in order as local output becomes available.

In three degree-1,024 CPU runs, the evaluator delivered all 32 encrypted replies and the client reaped it while the first JSON write was blocked. After the write resumed, all token IDs arrived in order. The existing streaming and error controls passed in the same runs. The full evaluator check is queued.

```bash
git -C "$evaluator" apply "$patches/radeon-client-reply-drain.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=3 -v -modfile "$modfile" \
	-run '^Test(AutonomousDrainsEncryptedRepliesWhileOutputIsBlocked|AutonomousStreamsBeforeEvaluatorFinishes|AutonomousStreamControls)$' .
```

## Verify and profile two streamed replies on the Radeon

Build the signed-bit streaming evaluator with the [shared gadget workspace](radeon-modup.md#share-the-gadget-workspace-between-the-model-and-selector). Use the same public prompt, trained export, and packed selector as the four-reply run. This check covers 72 model-block evaluations, both locally decrypted tokens, and the ciphertext handoff into the second model pass. The four-reply run exercises paired checkpoint renewal separately.

The runner records first-reply latency from client launch, time between replies, and client exit time. It checks that each token arrived while its selection was the latest completed selection. It also checks GPU work counts and samples client and evaluator memory. The optional VRAM counter measures board-wide allocation. The clocks include key enrollment and exclude the preliminary model-file checksum reads.

Use the existing OpenCL setup. Set `adapted` to the wider export directory, `binary` to the built evaluator client, and `board` to the Radeon device's sysfs directory. Choose an output path that does not yet exist.

```bash
timeout --signal=TERM --kill-after=20s 3h \
	python3 "$patches/run-radeon-profiled-generation.py" \
	--binary "$binary" --export "$adapted" \
	--oracle "$patches/tuned-radeon-factored-wider-prefill.json" \
	--out "$run/profiled" --gpu-memory-counter "$board/mem_info_vram_used" \
	--release-verified-weights
```

The runner saves streamed replies, arrival timestamps, memory samples, and the evaluator log as it runs. It writes `result.json` after the client exits and all checks pass. The harness has passed with archived model-block records and synthetic selector counters. The integrated Radeon measurement remains queued. [Runner checks](radeon-profiled-generation-smoke.json)

To inspect a live or interrupted capture, run the verifier against its existing directory. It checks each complete client reply against the oracle, its arrival record, the ordered model trace, and the selector's GPU work. It returns the verified reply count without requiring a final process status or writing a result file. The complete result still requires a successful client exit and the end-of-run counters.

For an evaluator with the [smaller-channel enrollment](radeon-packed-channel-ring.md#enroll-smaller-ring-channels-with-signed-bit-replies), pass `--small-channel-ring` to both the launch and progress commands. The verifier derives the added key bytes from the negotiated key shapes and checks that the evaluator reports degree 32,768 and its mapped channel keys before block evaluation. The model weights, prompt, selector schedule, and token checks follow the original two-reply profile. The smaller-channel verification passed an archived-trace replay with synthetic enrollment and device counters. The combined full-model Radeon run remains queued. [Replay results](radeon-profiled-generation-smoke.json)

Before the first streamed reply, the verifier checks the encrypted request, key setup records, ordered model blocks, and refresh counts as the records arrive. It reports completed and timed block counts separately because a completion record can arrive before its timing record. An archived Radeon prefill reproduced all 48 model block evaluations and 70 refreshes while the verified client reply count remained zero. [Prefill replay and rejection checks](radeon-profiled-generation-smoke.json)

```bash
python3 "$patches/run-radeon-profiled-generation.py" \
	--verify-progress --export "$adapted" \
	--oracle "$patches/tuned-radeon-factored-wider-prefill.json" \
	--out "$run/profiled"
```

### Profile on-demand refresh keys

Build the same evaluator with the [on-demand refresh-key patches](radeon-modup.md#expand-seeded-rotation-keys-on-demand). Add `--lazy-refresh-cache-mib 512` to the launch command and use a separate output directory. Pass the same budget to `--verify-progress` for that capture.

The verifier expects a 4,536,664,064-byte mapping from the enrolled key sizes. For a completed capture, it checks that the evaluator regenerated rotations and stayed within the cache budget. The report includes expansion and cache-hit counts. These checks cover mapped coefficients and retained rotation bytes. The memory samples also capture the client and evaluator resident memory and swap. A subprocess replay passed with simulated on-demand storage records at zero and 512 MiB. The trained Radeon run is queued behind the matched refresh check. [Replay scope](radeon-profiled-generation-smoke.json)

Add `--isolate-evaluator /dev/dri/renderD128` to check the client and evaluator boundary in the same streaming run. Use the same flag with `--verify-progress`. [Namespace setup and proof](radeon-local-evaluator-isolation.md#profile-streamed-replies-with-an-isolated-evaluator)

#### Sample the evaluator during encrypted prefill

The isolated pinned-rotation run on the RX 5700 XT reached the first two block evaluations. Together they took 616.211 seconds, including 340.337 seconds of refresh. The block was prepared once, in 19.886 seconds. The client had verified zero replies when these measurements were recorded. [Partial run data](radeon-pinned-prefill-resources.json)

Across 46 samples spanning 90.24 seconds during the next block, the evaluator used 91.36 CPU-seconds and its Radeon compute-engine counter advanced by 0.253 seconds. The process recorded 1,798 major faults and its swap occupancy grew by 388 MiB. The driver counter covers one client and one engine. The samples show where the evaluator spent the observed window and leave individual host operations and fault causes unresolved. [Linux DRM counters](https://github.com/torvalds/linux/blob/master/Documentation/gpu/drm-usage-stats.rst#utilization)

Two later CPU stack windows sampled the second position of block index 1. In the first window, 1,168 of 1,178 samples were in the compact time-mix input projection. The giant-step rotations accounted for 773 samples, including 332 in host modulus-down. The baby-step upload accounted for 394 samples, including 295 in host modulus-down. [Stack counts](radeon-pinned-prefill-resources.json)

In the second window, 1,115 of 1,121 samples were inside a refresh. Lattigo's modulus-up Trace appeared in 920 samples. Seeded key expansion appeared in 465 samples, including 379 inside Trace. Each window covered about 24 seconds of the same block evaluation. The counts measure sampled CPU work and overlap when one function calls another. [Stack counts](radeon-pinned-prefill-resources.json) · [Linux performance event interface](https://github.com/torvalds/linux/blob/master/include/uapi/linux/perf_event.h)

The file-backed cache targets repeated key expansion. Shared projection conversion targets the host modulus-down inside giant steps. The earlier two-block experiment checked shared conversion on the RX 5700 XT. The current isolated full-model evaluator still needs a measured run with the shared path. [Two-block conversion experiment](radeon-modup.md#share-modulus-conversion-across-projection-rotations)

The earlier completed run and the isolated pinned-key run used the same model export, fits, head, and prompt. They each ran 18 refreshes across the first ten block positions. The earlier run spent 246.1 s in refresh and 185.5 s in other encrypted evaluation. The isolated run spent 2,934.9 s and 1,324.4 s in those phases. Projection preparation also took longer, at 108.2 s compared with 17.1 s. The builds, key storage, isolation, and host activity differed. Each matched position has a completion record and a timing record. The isolated client had verified zero replies at this checkpoint. [Matched prefill positions and timings](radeon-matched-prefill.json) · [Earlier completed run](radeon-autonomous-full-instrumented.json)

The isolated pinned-key benchmark ended early to free the Radeon for the combined evaluator. The final verifier checked key enrollment, 15 of 48 prefill positions, and 26 refreshes. The evaluator reached neither vocabulary projection nor a reply. This capture provides partial model timing evidence. [Terminal prefill record](radeon-pinned-prefill-terminal.json)

### Size the compact circuit’s residual keys

The compact time mixer uses level 6 for its input projection. The packed vocabulary selector still needs 15 of the projection's non-power-of-two rotations at level 10. Lowering the other 37 keys to level 6 would save 446,169,088 bytes of seeded coefficients and 892,338,176 bytes of expanded coefficients. The calculation reproduces the existing residual mapping size. The smaller-ring channel keys keep their existing shape. A different residual key shape needs explicit client and evaluator negotiation. Encrypted generation with this plan remains untested. [Residual key budget](radeon-compact-residual-key-budget.json)

With an evaluator that supports the compact residual key mode, pass `--compact-residual-keys --small-channel-ring` to the capture runner and to `--verify-progress`. The verifier checks the request size and the mapped residual key size before counting a reply. The isolated namespace replay passed with archived model records and synthetic replies. [Capture checks](radeon-profiled-generation-smoke.json)

### Profile the file-backed rotation cache

Apply the [file-backed rotation cache patch](radeon-mapped-refresh-rotations.patch) and the [generation integration patch](radeon-mapped-refresh-generation.patch) after the streamed on-demand patch. Pass `--stream-mapped-keys --file-backed-refresh-cache` to both generation and `--verify-progress`. The heap-cache and pinned-rotation flags select the other cache profile.

The evaluator maps seeded coefficients as they arrive. It generates each rotation into a session-local file mapping on first use. A completed capture verifies the mapping size, the number of expanded rotations, and reuse of those rotations. The verifier still checks both streamed replies and the encrypted feedback handoff.

The streamed enrollment test on CPU matched three complete refresh ciphertexts to the eager reference. The isolated capture replay verified the option at the worker boundary, the prefill trace, and two synthetic replies. Trained Radeon generation with this cache remains to be measured. [Integration checks](radeon-lazy-seeded-refresh.json)

### Verify shared projection conversion during generation

Apply the [shared projection generation patch](radeon-shared-projection-generation.patch) to the file-backed rotation cache evaluator. Pass `--projection-moddown shared` to the capture runner and to `--verify-progress`. Select `stock` to count the original per-rotation conversions on the same evaluator build. The verifier checks the conversion count against each completed block and the number of prompt or decode positions processed in that block.

```bash
patch -d "$evaluator" -p1 < "$patches/radeon-shared-projection-generation.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -modfile "$modfile" \
	-run '^TestAutonomousProjectionDownBoundary$' .
```

In the isolated replay, both modes passed the full capture and live progress checks. Each replay used 72 archived model block records and two synthetic replies. The trained generation run with shared conversion is queued behind the file-backed control. [Projection replay evidence](radeon-profiled-generation-smoke.json)

### Generate and send seeded keys in sequence

The existing client builds the whole refresh-key set before sending it. In one isolated Radeon capture, refresh-key setup took 202.068 seconds and the following pipe write took 42.110 seconds. These intervals are client startup phases. [Verified enrollment timing](radeon-streamed-client-keys.json)

The prototype emits each seeded key after generation. It reuses one Galois key buffer per modulus level and keeps the existing key encoding. In a ring-degree-512 test, the standard and mapped receivers recovered identical key bytes and the following ciphertext. They produced identical refreshed ciphertexts, and the client checked all 32 intended slots. The test confirmed a fresh seed for every refresh rotation and checked that a closed pipe returns an error. [Wire and refresh checks](radeon-streamed-client-keys.json)

Apply the [client writer patch](radeon-streamed-client-keys.patch) and the [generation sender patch](radeon-streamed-client-generation.patch) after the [file-backed cache integration](radeon-mapped-refresh-generation.patch). Pass `--stream-generated-client-keys` to the capture runner and to `--verify-progress`. The startup record combines generation and writing time for each key set. The evaluator still reads the existing seeded wire format.

Run `TestStreamSeededEvaluationKeys` and `TestStreamGeneratedSplitRequest` for the writer and the seeded request entry point. The isolated capture replay verified that the client received the flag, that the evaluator environment omitted it, and that both synthetic replies matched their expected encrypted feedback trace. The full Go entry-point check and trained Radeon capture remain to be measured with this option. [Wiring checks](radeon-streamed-client-keys.json)

## Reuse evaluation keys across prompts

Apply the [persistent session patch](radeon-signed-persistent-session.patch) after the client streaming patch. Add `-autonomous-session` to the autonomous generation command and use `-signed-bit-reply` to select the signed-bit format. Send one JSON array of prompt token IDs per line on the client's standard input. The client prints a JSON object with a `token_ids` array after each prompt completes. Close standard input to end the session. Disable `-stream-replies` and diagnostic capture for this mode.

The signed-bit session enrolls the evaluator with an `RCL2` request. Subsequent `RCB1` requests carry a request header and encrypted inputs. The evaluator reuses the enrolled keys and clears recurrent state for each prompt. The client keeps its secret keys and decrypts replies locally. The previous reply format can use the same session workflow with its `RCL1` enrollment tag.

At ring degree 2,048, a separate evaluator with a synthetic recurrence returned 36 expected tokens across 18 prompts using six fresh key sets. The checks exercised state reset, completion acknowledgments, repeated enrollment, and attempts to change reply format mid-session. The full evaluator CLI and trained Radeon session still await verification. [Reduced-ring test evidence](radeon-signed-persistent-session.json)

```bash
git -C "$evaluator" apply "$patches/radeon-signed-persistent-session.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=3 -v -modfile "$modfile" \
	-run '^Test(PersistentAutonomousReplyFormats|PersistentAutonomousSessionBoundaries|PersistentReplyCLI)$' .
```
