# Write CKKS rotations into the GPU upload buffer

The evaluator writes each hoisted rotation into its slice of the existing OpenCL upload buffer. The buffer now holds the rotated ciphertext coefficients as soon as the key switches produce them. Previously, a set of temporary ciphertexts held a second copy until the evaluator packed the upload.

The degree-1,024 CPU check used the ported rotation function with upstream Lattigo v6.2.0. It encrypted seven inputs at each of two projection shapes. The 3,555,328 matching upload words include the original ciphertext and all rotated ciphertexts. Across six warm pairs per shape, the level-6 shape with 32 baby steps allocated 3.57 MB less per call. The level-2 shape with 8 baby steps allocated about 0.35 MB less per call. These decimal MB figures measure total allocation during each call. The test also checks that the original input ciphertext stays intact. [Allocation and parity results](radeon-direct-rotation-upload.json)

At degree 65,536 with 32 baby steps, the calculated temporary coefficient storage savings are 217 MiB per level-6 upload and 93 MiB per level-2 upload. The noncompact level-10 time projection would save 341 MiB. Full-evaluator peak memory and decode latency remain unmeasured with this patch.

The published build ran the grouped and packed channel branches on the RX 5700 XT at degree 65,536. Both used CPU hoisted rotations and GPU projection. Each layout passed 6,144 trained reference checks across six activations. The packed branch's maximum error was 1.37 × 10⁻⁷.

The optional GPU decomposition check used degree 32,768 and two trained inputs at each of levels 2, 6, and 10. The Radeon matched 8,126,464 decomposition coefficients modulo their respective primes. All six packed rotation buffers exactly matched the CPU control. Each case used two baby steps and one nonidentity rotation of stride 15. The production 32-baby-step GPU decomposition path awaits a matched device test. [Radeon correctness results](radeon-direct-rotation-upload.json)

## Reproduce the checks

Prepare the evaluator from [the packed enrollment recipe](radeon-packed-key-wire.md#reproduce-the-codec-checks). Apply the upload patch after the cached lookahead patch. The upload patch works with either enrollment format.

```bash
git -C "$evaluator" apply "$patches/radeon-direct-rotation-upload.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$run/evaluator.mod" -run '^TestDirectProjectionUpload$' .
```

For the trained channel check, set `PACKING_FIXTURE` to the block-23 reference fixture from the [adapted checkpoint export](radeon-5700xt.md#fit-shared-normalization-on-the-adapted-models-activations). The test uses six activations from that fixture. Set `RADEON_TEST_GPU='RX 5700 XT'` and use the OpenCL and heartbeat settings from the [Radeon setup](radeon-5700xt.md#radeon-key-switching-in-tuned-generation).

```bash
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$run/evaluator.mod" -run '^TestRadeonFourPackedChannelTiles$' .
```

To check the optional GPU decomposition path, set `RADEON_BLOCK_FIXTURE` to the same reference file and run `TestRadeonDecomposition`. That test compares the packed rotation coefficients directly against the CPU path.
