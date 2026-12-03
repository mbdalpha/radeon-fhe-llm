# Channel projection refit with fewer encrypted rotations

The paired channel projection uses 32 offsets within each group of encoded diagonals. Removing an offset from every group lets the evaluator skip its rotation and its ciphertext-by-plaintext products. This screen tests whether refitting the remaining weights preserves the trained block output.

The experiment uses zero-based block 5 from the wider-normalization export. It fits on 1,600 WikiText-2 training positions and scores 640 positions from the separate validation split. Each 96-token window reserves its first 16 positions for recurrent warm-up. The prefix uses exact RMS normalization to isolate model error from approximation and ciphertext error. [Checkpoint and export](radeon-5700xt.md#verify-full-model-state-renewal-with-wider-normalization) · [Raw assessment](radeon-sparse-channel-refit.json)

The screen ranks offsets by squared paired-projection weights weighted by the training feature second moments. It removes the lowest-ranked offsets and fits a ridge correction within the remaining weight support. The penalty is 0.01 times the mean diagonal of the training feature second-moment matrix. Output rows with the same cyclic support share a regression.

| Offsets removed | Relative block RMS after masking | Relative block RMS after refitting |
|---:|---:|---:|
| 4 | 12.63% | 11.96% |
| 8 | 19.65% | 17.04% |
| 16 | 26.79% | 24.02% |

Relative block RMS divides the output error norm by the dense block output norm, using the same validation positions for each arm. Each refit reduced block error, and all three exceeded the 3% threshold for advancing to a device timing trial. This is a one-block plaintext quality screen. The current encrypted decoder uses the dense weights.

## Refit the readout after removing whole channels

A separate experiment retained 2,048 of the 4,096 hidden channels in blocks 5 and 6. This width corresponds to two projection tiles. Each retained channel kept its trained input weights and polynomial gates. Both blocks used the training and validation cohorts above. Dense replay matched the plaintext reference exactly on all validation positions. [Packed channel layout](radeon-5700xt.md#pack-the-four-channel-tiles-into-one-ciphertext) · [Raw assessment](radeon-channel-width-refit.json)

The first ranking uses each readout column's squared norm. The second weights that norm by the corresponding hidden channel's mean squared activation on training positions. For each ranking, a ridge regression learns to predict the removed channels' output from the retained channels. The fit adds a correction to the retained readout columns. The penalty is 0.01 times the mean diagonal of the retained training activations' Gram matrix.

| Block | Channel ranking | Relative block RMS after pruning | Relative block RMS after refitting |
|---:|---|---:|---:|
| 5 | Readout column norm | 19.62% | 28.12% |
| 5 | Training activation and readout norm | 15.32% | 17.84% |
| 6 | Readout column norm | 18.45% | 32.74% |
| 6 | Training activation and readout norm | 16.18% | 18.79% |

The refit increased held-out block error in all four comparisons. Every candidate exceeded the 3% threshold for a device trial. The result covers block outputs on plaintext validation positions.
