# Screen a vocabulary router for encrypted decoding

The current evaluator compares scores from all 50,277 tokens. The screen tests an affine router with 256 outputs. The router selects one group, then the original head scores determine the token within that group. The layout pads each group to 256 slots. Only the router weights and the order of the vocabulary head change.

The experiment compares balanced token-ID groups with groups built from the geometry of the original output weights. It fits each partition to either the maximum reference logit per group or the original head's winning group. A control always picks the most frequent group in the training data.

The script fits on public WikiText-2 training windows. It checks teacher top-1 agreement and next-token accuracy on teacher-forced validation windows. It evaluates the best qualifying router on a disjoint test set and exports the router only after that test passes. The report also includes teacher group recall at 2, 4, and 8 groups. Those figures show whether a wider shortlist deserves a separate experiment. They are outside the single-group result.

An encrypted implementation would still evaluate the full vocabulary head in this design. It would multiply the logits by an encrypted group mask and reduce them to the selected group's scores, then compare the local candidates. Both comparisons would operate on 256 scores. Packing, mask accuracy, refresh counts, and end-to-end speed still need an encrypted measurement. [Related adaptive softmax research](https://arxiv.org/abs/1609.04309)

## Run the screen

Use the adapted checkpoint, tokenizer, WikiText-2 splits, and affine map archive from the [normalization study](radeon-5700xt.md#fit-shared-normalization-on-the-adapted-models-activations). The script checks their digests. Set `run` to an empty writable directory.

```bash
env PYTHONPATH="$PWD/pretrained" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
	TOKENIZERS_PARALLELISM=false \
	python results/screen_ssm_vocabulary_router.py \
	--checkpoint "$checkpoint" --tokenizer pretrained/inputs/tokenizer.json \
	--train "$wiki/train.parquet" --validation "$wiki/validation.parquet" --test "$wiki/test.parquet" \
	--affine-report results/radeon-ssm-affine-normalization.json --affine-maps "$affine_maps" \
	--out "$run/router.json" --weights "$run/router.npz"
```

The synthetic controls check padding, token coverage, ties, the exact within-group choice, and the checkpoint-to-export path. The adapted checkpoint run is queued.

## Check the encrypted packing

The ciphertext test uses a complex ciphertext to pack both score halves. It expands one encrypted group mask across the score slots. A ciphertext multiplication and rotations then sum each local score across groups. The result repeats every local slot block, so the evaluator can narrow the logical slot count for the next comparison. Multiplying the expanded group mask by the local mask also reconstructs both vocabulary masks for encrypted token feedback.

Both layouts passed at ring degree 256 with 16 groups of 16 scores. Each layout used five fresh keys, four exact group masks at shard boundaries, and a group mask with 0.1% weight on another group. The test checked every slot of the packed group mask, the collapsed scores, and both expanded feedback masks. The largest score error across both layouts was below 1.0 × 10⁻⁷ in this run. The test supplies both encrypted masks. It exercises their arithmetic, so learned group choice and encrypted comparison accuracy remain separate checks. [Measured results and layout counts](radeon-router-packing.json)

The degree-65,536 layout uses 511 diagonals in one transform or 31 diagonals in each of two transforms. The first factored transform uses 4,096 logical slots and the second uses 32,768. The second transform costs an additional CKKS level. A plaintext check verified all 65,536 broadcast entries in each full-size layout. These counts give no device latency estimate.

The current full-model head emits level-zero logits. For an integrated test, first refresh the packed scores while the wide refresh context is available. The current selector already performs a wide refresh at this boundary. Measure the reused refresh, the two smaller comparisons, and the group mask and feedback operations together.

```bash
git apply results/radeon-router-packing-test.patch
go -C ckks test -p 1 -parallel 1 -count=1 -v -run '^TestVocabularyRouterPacking$' .
```
