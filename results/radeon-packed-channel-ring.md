# Packed Radeon channels in a smaller ring

The RX 5700 XT ran the same trained block-15 channel weights, gate, and readout at ring degrees 65,536 and 32,768. The smaller arm switched the input into the smaller ring, evaluated the packed channel, then switched the result back to the original ring for residual addition. Both arms used the same modulus primes for the projection and ran 64 GPU groups per activation.

| Ring degree | Median channel time | Range |
|---|---:|---:|
| 65,536 | 5.581 s | 5.471–6.440 s |
| 32,768, including both switches | 2.858 s | 2.506–3.084 s |

The smaller ring finished sooner in all six timed pairs, with a median paired reduction of 48.4%. The two switches together took a median of 0.100 s. Each pair used the same ciphertext in both arms. The test encrypted six distinct measured activations and alternated which arm ran first after a warm-up pair. The returned ciphertext retained 1,024 logical slots, the required level, and the original scale. The test checked all 32,768 expanded slots against the fixture, with a maximum timed error of 3.84 × 10⁻⁷. Recent host I/O pressure was 63.83% at setup. [Measured pairs](radeon-packed-channel-ring.json)

The fixture starts at a stored plaintext channel-normalization output, which the test encrypts before the timer. The test leaves live normalization, recurrent state, and final token latency open. [Device test source](radeon-packed-channel-ring-test.patch)

## Budget the additional evaluation keys

The two ring-switch keys and the smaller ring's 65 Galois keys and one relinearization key would add 771.8 MB of serialized keys. The calculated payload falls to 385.9 MB if all these keys are seed-compressed. These figures draw on the pinned Lattigo serialization format and exclude the existing enrollment keys and protocol framing. The device test generated keys in one process. Enrollment time and memory use with these keys remain unmeasured. [Key sizes and parameter screen](radeon-channel-ring-keys.json) · [Lattigo key serialization](https://github.com/tuneinsight/lattigo/blob/v6.2.0/core/rlwe/keys.go)

The smaller ring uses an independent secret and a native evaluation-key modulus of about 472 bits. The pinned ordinary-RLWE table gives a 712-bit modulus bound at degree 32,768 for a weight-192 secret and error standard deviation 3.2 at its 128-bit target. Lattigo generates both bridge keys at degree 65,536 and embeds the smaller secret as a polynomial in `X²`. Each bridge key encrypts gadget multiples of its input secret under its output secret. The table comparison covers the native smaller-ring keys. The structured and joint exposures of the two bridge keys still require analysis for private inputs. [Pinned parameter table](https://github.com/jdumezy/rlwe-params/blob/2eb0e137e2874b03167956eeeb32d34632be41fe/tables/128bits_security.md) · [Lattigo ring-switch key generation](https://github.com/tuneinsight/lattigo/blob/v6.2.0/core/rlwe/keygenerator.go#L245)

Set `upstream` to the checkout of the pinned table revision.

```bash
python results/check-radeon-channel-ring-keys.py results/radeon-factored-moduli.json "$upstream"
```

## Reproduce the channel benchmark

Prepare the evaluator and module file from the autonomous generation recipe. Keep the same OpenCL loader and Radeon heartbeat. Set `reference` to the directory containing the trained block-15 reference from the shared-normalization export. [Evaluator recipe](radeon-encrypted-vocab.md#check-full-model-autonomous-generation)

```bash
git -C "$evaluator" apply "$patches/radeon-packed-channel-ring-test.patch"

env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=6GiB \
	RADEON_TEST_GPU='RX 5700 XT' PACKING_FIXTURE="$reference/pbd430a-block-15.bin" \
	RADEON_SMALL_CHANNEL_REPORT="$run/packed-channel-ring.json" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 15m \
	-modfile "$run/evaluator.mod" -run '^Test(ChannelRingBridgeCPU|RadeonPackedChannelSmallerRing)$' .
```

## Enroll smaller-ring channels with signed-bit replies

The [combined evaluator patch](radeon-signed-bit-small-channel.patch) lets the client request the smaller packed channel circuit and signed-bit token replies in one session. The client generates the model, channel, and reply secrets locally. The evaluator receives the public evaluation keys for the channel and both directions of the channel bridge, plus the key for switching replies. The channel branch runs at degree 32,768. The residual stream, recurrent state, and selector use degree 65,536.

The combined request passed three fresh-key CPU fixture trials in a separate evaluator process and three more inside the evaluator namespaces. Each worker switched into the smaller ring, rotated one encrypted vector, switched back, and returned a signed-bit reply that the client decoded after exit. The ordinary signed-bit request and smaller-ring key validation passed in the same build. The CPU fixture uses reduced ring degrees. The combined full-model Radeon path and the bridge keys' joint security remain unverified. [Transport checks](radeon-signed-bit-small-channel.json)

Apply the patch to the [signed-bit evaluator build](radeon-signed-bit-live-stages.md). Compile the evaluator and use `-block-log-n 16 -autonomous -small-channel-ring -signed-bit-reply` on the generation client. The evaluator reads the request format from the pipe. Use the existing public prompt fixtures for this experiment.

To repeat the isolated CPU check, build the test binary from the same source and run the [namespace test launcher](radeon-local-evaluator-isolation.md#reproduce-the-cpu-transport-check) with `signed-bit-small-channel` as its third argument.

The [combined cache recipe](radeon-modup.md#use-compact-archives-with-the-smaller-channel-ring) prepares separate channel archives for the two ring configurations and reuses the time-mix archives.

## Check the smaller channel inside two trained blocks

The RX 5700 XT evaluated blocks 15 and 16 at two consecutive encrypted positions. At each position, both channel rings used the same live normalized ciphertext. The evaluator carried the smaller ring's result through the residual into the next block and retained encrypted time state between positions. Block 15 used sequential normalization and block 16 shared normalization between branches.

The smaller ring finished first in four of four paired channel timings. The channel median was 41.02 s at degree 65,536 and 20.77 s at degree 32,768, including both switches in the smaller arm. The respective ranges were 37.14–47.13 s and 18.09–22.80 s. Each arm ran 64 GPU projection groups per pair. The timings cover the channel branch in one session, including neither model enrollment nor the rest of the block. The test did not profile the cause of the timing variation. [Raw pairs and summaries](radeon-packed-channel-ring-live.json)

The largest difference between the two channel paths was 3.52 × 10⁻⁶ across all 32,768 physical slots per check. The largest error in the 4,096 block-output values was 2.41 × 10⁻⁶ against the trained fixture. The test completed four bootstraps with zero GPU modulus-down fallbacks. Full-model latency and the bridge keys' joint security remain open.

Start with the channel benchmark source above. Prepare the five-position export and normalization fits for blocks 15 through 17 using the [shared-normalization recipe](radeon-5700xt.md#share-input-normalization-across-both-model-branches). Use the first two blocks and positions from that export. Check the reference and weight file hashes against the result.

```bash
git -C "$evaluator" apply "$patches/radeon-packed-channel-ring-live-test.patch"

env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=11GiB \
	RADEON_TEST_GPU='RX 5700 XT' RADEON_SMALL_CHANNEL_EXPORT="$run/export" \
	RADEON_VARIANCE_BIAS_FITS="$run/fits.json" \
	RADEON_SMALL_CHANNEL_LIVE_REPORT="$run/packed-channel-ring-live.json" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 45m \
	-modfile "$run/evaluator.mod" -run '^TestRadeonPackedChannelSmallerRingLive$' .
```

## Use fixed time projections with smaller channels

The model ring still owns the time recurrence and residual. Both channel layouts can reuse the fixed time projection archives. Changing the channel ring opens separate channel archives. The final block retains its position-dependent time input and reuses its fixed readout archive. An isolated CPU check compared 3,194,880 projection residues against fresh encodings in eight cold, warm, and final-block cases. Every comparison matched. The test used the production ring degrees and synthetic projections with 64 model channels. [CPU evidence and patch digests](radeon-static-mixed-channel.json)

Start from the smaller-ring evaluator with compact archives. Apply the fixed scan and its archive support with the overlapping files excluded, then apply the integration patch.

```bash
git -C "$evaluator" apply --exclude=ckks/block.go --exclude=ckks/compact_time_mix.go \
	--exclude=ckks/split.go "$patches/radeon-static-balanced-scan.patch"
git -C "$evaluator" apply --include=ckks/scaled_scan_static_radeon_test.go \
	--include=ckks/static_scan_archive_test.go "$patches/radeon-static-scan-projection-cache.patch"
git -C "$evaluator" apply "$patches/radeon-static-mixed-channel.patch"
go -C "$evaluator/ckks" test -p 1 -v -count=1 -modfile "$modfile" \
	-run '^TestCompactArchiveWithSmallerRing$' .
```

For generation, set `RADEON_SCAN_WINDOW=32`, `RADEON_SCAN_STATIC_PROJECTION=1`, and `RADEON_COMPACT_PROJECTION_CACHE_DIR` on the evaluator. Use `-small-channel-ring -signed-bit-reply` on the autonomous client. The queued `TestRadeonStaticScanWithSmallerChannels` compares two trained blocks at both channel ring degrees. Each arm carries its own encrypted recurrent state and residuals. Full-model latency for the combined circuit remains unmeasured. Use public inputs for the bridge-key experiment. [Integration and trained comparison source](radeon-static-mixed-channel.patch)
