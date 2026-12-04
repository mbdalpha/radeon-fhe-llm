# Screen a time-readout correction for block 9

This trial adds block 9 to the twelve-block shared-normalization layout. It folds a learned channel-output correction into the time readout, which already has an encrypted projection. The fit chose the dense form by mean squared channel error on separate ranking windows from the training split.

The dense form and the affine-only arm both missed the perplexity and next-token agreement thresholds on the same 2,560 WikiText-2 validation tokens as the twelve-block control. The dense form reduced ranking-window error and lost three validation-token matches relative to the affine-only arm. The twelve-block layout remains the tested encrypted model. [Validation measurements](radeon-ssm-time-readout-refit.json)

Use the same checkpoint, data files, and twelve-block affine map archive. [Shared-normalization inputs](radeon-5700xt.md#fit-shared-normalization-on-the-adapted-models-activations)

```bash
env PYTHONPATH="$PWD/pretrained" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
	python results/screen_ssm_time_readout_refit.py \
	--checkpoint "$checkpoint" --tokenizer pretrained/inputs/tokenizer.json \
	--train "$wiki/train.parquet" --validation "$wiki/validation.parquet" \
	--previous results/radeon-ssm-parallel-branches.json \
	--base results/radeon-ssm-affine-normalization.json --base-maps "$run/affine-maps.npz" \
	--out "$run/time-readout-refit.json"
```
