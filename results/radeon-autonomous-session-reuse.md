# Reuse evaluation keys in a full Radeon session

The RX 5700 XT evaluated the 24-block adapted model twice in one autonomous session. Both requests used the same two-token public prompt and returned the two reference tokens. The evaluator selected the tokens and built the encrypted feedback embedding inside each request. The client retained the decryption keys.

| Request | Encrypted input positions | Client request bytes | Evaluation-key enrollment |
| --- | ---: | ---: | --- |
| First | 2 | 6,640,234,179 | Yes |
| Second | 2 | 29,361,192 | Reused |

The second request carries its encrypted prompt and a 12-byte header. The evaluator completed 144 encrypted block evaluations and 9,520 model-context modulus-down conversions with zero fallbacks. Both feedback traces matched the ciphertext reaching the next model position. The session took 9,529 seconds including setup. [Measured session and token IDs](radeon-autonomous-session-reuse-device.json)

The recorded phases took 31.4 and 31.6 minutes for the follow-up token in each request. Encrypted token selection took 9.8–10.0 minutes. Model evaluation took 18.0–18.2 minutes, including about 9.1 minutes of ciphertext refresh. The phase totals include block preparation and vocabulary projection and exclude setup and encrypted feedback. [Phase timings](radeon-autonomous-session-phases.json)

The two hardware requests repeat the same prompt. The earlier split-process CPU test covered three different prompts with a synthetic CKKS recurrence. The distinct-prompt test with the trained Radeon model remains separate.

## Reproduce the session

Prepare the [full autonomous evaluator and public prompt](radeon-encrypted-vocab.md#check-full-model-autonomous-generation). Apply the [session reuse patch](radeon-autonomous-session-reuse.patch) after the [projection lookahead patch](radeon-projection-lookahead.patch). Rebuild the evaluator. Unset the two single-request diagnostic variables.

```bash
unset RADEON_TEST_AUTONOMOUS_STAGE_FILE RADEON_TEST_AUTONOMOUS_SHADOW_FILE
jq -c '.prompt_token_ids, .prompt_token_ids' "$oracle"
```

Pipe those two lines into the existing full-model command with `-autonomous-session` added. Keep the encrypted feedback trace enabled. Save the client replies and evaluator log together with the total session wall time in seconds.

```bash
python results/verify-radeon-autonomous-session.py \
	--log "$run/evaluator.log" --replies "$run/client-replies.jsonl" \
	--elapsed "$run/elapsed" --out "$run/session-verified.json" \
	--phases "$run/session-phases.json"
```

## Decrypt replies after the evaluator exits

The optional `-defer-reply-decryption` client reads and validates the whole prompt batch before launching the evaluator. It enrolls evaluation keys once and buffers the encrypted replies. It checks the response framing and waits for the evaluator command to exit successfully before decrypting. The client decodes the whole batch before writing reply records. A local reply decoding error therefore cannot change which prompts the evaluator receives in that session. [Protocol patch](radeon-autonomous-deferred-decryption.patch) · [Lattigo security model](https://github.com/tuneinsight/lattigo/blob/v6.2.0/SECURITY.md)

The separate-process CPU test used a synthetic CKKS recurrence with three different prompts and two encrypted replies per prompt. All three success trials returned the expected replies after the evaluator exited. In three wrong-key trials and three evaluator-failure trials, the evaluator finished all prompts and the client emitted no reply records. Restoring early decryption caused the wrong-key control to abort before all prompts finished. The full package's targeted CLI check also rejected the flag outside an autonomous session. The trained Radeon test with this option remains pending. [Process and CLI results](radeon-autonomous-deferred-decryption.json)

Apply the patch after session reuse and rebuild. Add `-defer-reply-decryption` to the autonomous session command. Supply up to 32 newline-delimited prompt arrays followed by end of input. The output remains one JSON record per prompt, in input order.

```bash
git -C "$evaluator" apply "$patches/radeon-autonomous-deferred-decryption.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 \
	-modfile "$run/evaluator.mod" \
	-run '^TestAutonomousDeferred(Decryption|PromptLimit|FlagRequiresSession)$' .
go -C "$evaluator/ckks" build -p 2 -modfile "$run/evaluator.mod" -o "$run/radeon-ckks" .
```
