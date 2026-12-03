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
