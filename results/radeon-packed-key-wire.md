# Pack CKKS evaluation keys for enrollment

The client sends each seeded key coefficient in the minimum whole-byte width for its RNS modulus. The evaluator restores the exact coefficients into its existing file-backed key layout and regenerates the seeded components. The same moduli, keys, and ciphertext operations apply. The packed format uses the `RCL2` enrollment tag. Later requests in a reusable session use the existing continuation format.

| First request with two encrypted inputs | Bytes | Evidence |
| --- | ---: | --- |
| Current seeded format | 6,640,234,179 | Measured in the full trained Radeon run |
| Packed seeded format | 4,966,257,416 | Calculated from the same degree-65,536 key plan |
| Reduction | 1,673,976,763 | 25.2% of the first request |

The byte calculation covers residual and refresh keys, the compact reply switch key, the request header, and both encrypted inputs. The evaluator's refresh-key mapping stays at 9.07 GB. [Byte budget](radeon-packed-key-wire.json) · [Full-model baseline](radeon-autonomous-full-instrumented.json)

The degree-1,024 CPU checks round-tripped three actual key layouts, compared serialized coefficients, and decrypted rotations. Both formats produced identical mapped key coefficients and passed a bootstrap and rotation check in two repetitions. The codec rejected truncated input and out-of-range coefficients. A reduced-ring split-process check used real CKKS and a synthetic recurrence. Three sessions with three prompts each returned the expected encrypted replies. Full-degree device time, peak memory, and transfer rate remain unmeasured with packed enrollment.

## Reproduce the codec checks

Prepare the [full-model autonomous evaluator](radeon-encrypted-vocab.md#check-full-model-autonomous-generation). After the live-stage diagnostic, projection lookahead, and autonomous session reuse patches, apply these patches in order.

```bash
git -C "$evaluator" apply "$patches/radeon-streamed-mapped-keys.patch"
git -C "$evaluator" apply "$patches/radeon-cached-lookahead.patch"
git -C "$evaluator" apply "$patches/radeon-autonomous-wire-budget-test.patch"
git -C "$evaluator" apply "$patches/radeon-packed-key-wire.patch"

go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
    -modfile "$run/evaluator.mod" \
    -run '^(TestPacked(EvaluationKey|AutonomousRequestBudget)|TestRejectNoncanonicalPackedResidue|TestStreamMappedKeyWire|TestAutonomousPackedEnrollmentAcrossProcesses)$' .
```

For an experimental autonomous session, build both processes with the patch. Set `RADEON_PACK_SEEDED_COEFFICIENTS=1` on the client and pass `-autonomous -autonomous-session`. Set `RADEON_BOOTSTRAP_KEY_DIR` and `RADEON_RESIDUAL_KEY_DIR` to writable directories on the evaluator and set `RADEON_MAPPED_KEY_COMPONENTS=all`. Use public prompts with this experimental profile.
