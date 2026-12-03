# Size a Radeon vocabulary projection

The Radeon client uses a dense 50,277-token vocabulary head. For a hidden vector `h`, the head multiplies every logit by the same positive factor `1 / RMS(h)`. Greedy selection therefore has the same mathematical ordering when the evaluator folds the channel gains into the head weights and omits the final RMS normalization. Raw logit margins still depend on that factor.

The plaintext check used six real final-block fixture outputs and 21 sampled vocabulary rows from the trained checkpoint. The two forms agreed within 2.49 × 10⁻¹⁴ after rescaling. A second check compared 180 complex values from a mirror of the packed projection with the dense reference. Its largest discrepancy was 6.21 × 10⁻¹⁶. These checks cover arithmetic and indexing on sampled plaintexts. [Measured values and packing counts](radeon-encrypted-vocab-geometry.json)

## Compare the projection layouts

Start with the ring degree 65,536 evaluator and a head input at level 1. The count assumes 1,024 input channels, two active ciphertext modulus primes, and 32 baby steps per projection group. The input repeats across vocabulary tiles. The evaluator can share baby rotations when the projections use the same input and packing. The complex layout places one real-logit tile in each component and uses a conjugation to split a pair. [Baby-step giant-step reference](https://eprint.iacr.org/2018/244)

| Slots per ciphertext | Projection layout | Projections | Giant rotations | OpenCL groups | Encoded diagonals |
|---:|---|---:|---:|---:|---:|
| 8,192 | Real | 7 | 217 | 224 | 1.75 GiB |
| 8,192 | Complex pairs | 4 | 124 | 128 | 1 GiB |
| 32,768 | Real | 2 | 62 | 64 | 2 GiB |
| 32,768 | Complex pair | 1 | 31 | 32 | 1 GiB |

At 32,768 slots, the complex pair covers all vocabulary rows in one projection. The model counts one conjugation to obtain both real outputs and a 32 MiB OpenCL buffer for one diagonal group. Padding occupies unused lanes. A selector must exclude those lanes from the winner. The table counts projection work. Device timing and head ciphertext precision remain open.

A balanced maximum over 50,277 valid logits has 16 comparison rounds. The level-1 projection would leave its output at level 0. Encrypted comparison therefore needs its own refresh and precision measurements. Autoregressive feedback then needs to select the original tied embedding row under encryption. The existing Blackwell implementation demonstrates these two stages with hybrid CKKS and TFHE on its own backend. [Blackwell encrypted feedback](perseus-blackwell.md#generate-with-encrypted-server-side-feedback) · [Perseus scheme switching](https://github.com/gladia-research-group/perseus#features)

## Repeat the plaintext check

Set `reference` to the final-block fixture directory from the [12-block adaptation](radeon-5700xt.md#measure-the-full-12-block-adaptation). Run with NumPy installed.

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-encrypted-vocab.py \
	--head "$reference/client-head.bin" --fixture "$reference/pbd430a-block-23.bin"
```

To check all vocabulary rows, add `--full-vocabulary`, `--expected-head-sha256`, and `--expected-fixture-sha256`. Use the export's matching head and fixture digests.
