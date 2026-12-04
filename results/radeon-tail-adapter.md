# Screen a polynomial replacement for late recurrent blocks

The screen keeps the adapted checkpoint's first 20 or 22 blocks and predicts the full model's normalized final hidden state. Both arms use the existing vocabulary head. The affine arm maps the early hidden state directly. The quadratic arm adds a low-rank projection, a square, and a linear readout. Feature centering is folded into public weight matrices and offsets.

The script fits on WikiText-2 training windows. It checks all four arms on validation windows, then tests the smallest qualifying arm on the independent test split. Qualification uses perplexity and teacher top-1 agreement. The script exports weights only when the chosen arm also passes the test thresholds.

## Run the screen

Use the checkpoint, tokenizer, WikiText-2 files, and affine map archive from the [verified shared-normalization study](radeon-5700xt.md#fit-shared-normalization-on-the-adapted-models-activations). The script checks their digests against the report. Set `run` to an empty writable directory.

```bash
env PYTHONPATH="$PWD/pretrained" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
	TOKENIZERS_PARALLELISM=false \
	python results/screen_ssm_tail_adapter.py \
	--checkpoint "$checkpoint" --tokenizer pretrained/inputs/tokenizer.json \
	--train "$wiki/train.parquet" --validation "$wiki/validation.parquet" --test "$wiki/test.parquet" \
	--affine-report results/radeon-ssm-affine-normalization.json --affine-maps "$affine_maps" \
	--out "$run/tail-adapter.json" --weights "$run/tail-adapter.npz"
```

The weight archive applies `x @ linear + bias` and, for the quadratic arm, adds `square(x @ directions + direction_bias) @ readout`. The output enters the existing head before the final gain. The screen checks the folded float32 weights against the float64 fit. The CKKS circuit and its latency require separate device measurements.
