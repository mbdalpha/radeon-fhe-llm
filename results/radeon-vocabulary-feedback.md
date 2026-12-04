# Encrypted embedding feedback on the RX 5700 XT

These tests start with a known encrypted token mask. They project through the trained public vocabulary head to produce the encrypted embedding for the next recurrent step. The tests use token 50,276, ring degree 65,536, and a 1,024-channel embedding. The timed region covers the feedback projection, including GPU transfers and host-side processing. Key generation, mask encryption, client checks, token selection, and model evaluation are outside the timer.

## Reuse encoded embedding weights

| Weight preparation | Projection wall time |
|---|---:|
| Stream and encode | 13.909 s |
| Build and map the archive | 15.777 s |
| Reuse the open mapping | 1.592 s |

The three arms ran once in table order, with the same ciphertexts and key. Each ran 32 GPU projection groups. Cache creation wrote a 1,073,741,952-byte archive. Reuse kept the mapping open. Both archive arms produced identical RNS residues to the streamed arm and met the same level, scale, and slot checks. The streamed output matched the trained embedding across all 1,024 channels, with a maximum absolute error of 9.14 × 10⁻⁷. The host started with 69.85% recent I/O pressure. The result measures reuse within a session. [Per-arm measurements](radeon-vocabulary-feedback-archive.json)

## Share the giant-step modulus-down

With the archive mapped in both arms, the evaluator can accumulate rotated terms in the extended modulus before reducing the sum. This changes the host-side basis-conversion schedule while retaining the same 32 GPU projection groups.

| Warm-cache mode | Median projection wall time | CPU modulus-down conversions per projection |
|---|---:|---:|
| Separate conversions | 1.442 s | 62 |
| Shared conversion | 1.055 s | 2 |

Shared conversion finished sooner in all five pairs, with a median within-pair wall-time reduction of 25.2%. Pairs alternated which arm ran first and reused a single encrypted input. All decoded channels matched between the arms. The maximum absolute error against the trained embedding was 9.71 × 10⁻⁷. The host started with 73.07% recent I/O pressure. These timings leave full-generation latency, archive reuse across varying CKKS scales, and peak device memory open. [Paired measurements](radeon-vocabulary-feedback-shared-moddown.json)

## Reproduce the component tests

Prepare the instrumented evaluator, patched Lattigo module file, OpenCL environment, and Radeon heartbeat from the [autonomous generation recipe](radeon-encrypted-vocab.md#check-full-model-autonomous-generation). Apply the lookahead, [reusable session](radeon-autonomous-session-reuse.patch), and [cached lookahead](radeon-cached-lookahead.patch) patches in that order. Set `RADEON_VOCABULARY_HEAD` to the absolute path of the [wider normalization export](../README.md#export-the-wider-normalization-ranges) file `reference/client-head.bin`. The JSON reports record its SHA-256 digest.

Apply the test patches in order. The second patch adds the shared conversion to the projection code and its comparison test. These overlays run the component tests directly.

```bash
git -C "$evaluator" apply "$patches/radeon-vocabulary-feedback-archive.patch"
RADEON_VOCABULARY_ARCHIVE_REPORT="$run/feedback-archive.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 -timeout 25m \
	-modfile "$run/evaluator.mod" -run '^TestRadeonVocabularyFeedbackArchiveReuse$' .

git -C "$evaluator" apply "$patches/radeon-vocabulary-feedback-shared-moddown.patch"
RADEON_VOCABULARY_SHARED_DOWN_REPORT="$run/feedback-shared-moddown.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 -timeout 25m \
	-modfile "$run/evaluator.mod" -run '^TestRadeonVocabularyFeedbackSharedModDown$' .
```
