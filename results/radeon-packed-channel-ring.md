# Packed Radeon channels in a smaller ring

The RX 5700 XT ran the same trained block-15 channel weights, gate, and readout at ring degrees 65,536 and 32,768. The smaller arm switched the input into the smaller ring, evaluated the packed channel, then switched the result back to the original ring for residual addition. Both arms used the same modulus primes for the projection and ran 64 GPU groups per activation.

| Ring degree | Median channel time | Range |
|---|---:|---:|
| 65,536 | 5.581 s | 5.471–6.440 s |
| 32,768, including both switches | 2.858 s | 2.506–3.084 s |

The smaller ring finished sooner in all six timed pairs, with a median paired reduction of 48.4%. The two switches together took a median of 0.100 s. Each pair used the same ciphertext in both arms. The test encrypted six distinct measured activations and alternated which arm ran first after a warm-up pair. The returned ciphertext retained 1,024 logical slots, the required level, and the original scale. The test checked all 32,768 expanded slots against the fixture, with a maximum timed error of 3.84 × 10⁻⁷. Recent host I/O pressure was 63.83% at setup. [Measured pairs](radeon-packed-channel-ring.json)

The fixture starts at a stored plaintext channel-normalization output, which the test encrypts before the timer. The test leaves live normalization, recurrent state, and final token latency open. The smaller ring's extended projection modulus has a bit length of 472. The cross-ring evaluation keys require their own security analysis before use with private inputs. [Device test source](radeon-packed-channel-ring-test.patch)

Prepare the evaluator and module file from the autonomous generation recipe. Keep the same OpenCL loader and Radeon heartbeat. Set `reference` to the directory containing the trained block-15 reference from the shared-normalization export. [Evaluator recipe](radeon-encrypted-vocab.md#check-full-model-autonomous-generation)

```bash
git -C "$evaluator" apply "$patches/radeon-packed-channel-ring-test.patch"

env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=6GiB \
	RADEON_TEST_GPU='RX 5700 XT' PACKING_FIXTURE="$reference/pbd430a-block-15.bin" \
	RADEON_SMALL_CHANNEL_REPORT="$run/packed-channel-ring.json" \
	go -C "$evaluator/ckks" test -p 2 -parallel 1 -v -count=1 -timeout 15m \
	-modfile "$run/evaluator.mod" -run '^Test(ChannelRingBridgeCPU|RadeonPackedChannelSmallerRing)$' .
```
