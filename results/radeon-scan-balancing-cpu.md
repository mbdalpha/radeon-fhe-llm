# Balance longer CKKS scan windows

The recurrent scan uses a trained decay per channel. A longer window reduces how often the evaluator refreshes a saved scan checkpoint. Folding the decay into the input projection makes some projection and readout factors larger. A per-channel power of two balances the two factors without changing the linear recurrence.

The 24-block export has 24,576 scan channels. At 32 positions per window, the largest projection or readout factor fell from 26.88 to 1.94. At 64 positions, it fell from 41.37 to 8.31. [Coefficient bounds and ciphertext checks](radeon-scan-balancing-cpu.json)

## Check ciphertext accuracy at renewal

The CPU test ran with CKKS ring degree 1,024. It reused recorded trained projections with bounded amplitude variation over 68 positions and checked each arm against the plaintext recurrence. One cohort sampled blocks 15, 16, and 17 by decay. A second cohort included the channels in blocks 1, 18, and 20 that set the coefficient bounds. Each cohort used two independent keys.

On the extreme channels, refreshing the balanced checkpoint directly raised the 32-position readout error to 7.85 × 10⁻⁴. Saving the checkpoint in its original units kept the worst error below 1.64 × 10⁻⁷. The corresponding 64-position errors were 1.58 × 10⁻³ and 1.33 × 10⁻⁷. The candidate kept two renewals for the 32-position window and one for the 64-position window. After refresh, it used one plaintext multiplication and rescale to restore the balanced accumulator.

## Reproduce the coefficient screen

Use the weights-only files from the complete 24-block adaptation. Set `adapted` to the export directory. The screen reads the trained decay, gain, and direct readout coefficients. [Export the adapted model](radeon-5700xt.md#measure-the-full-12-block-adaptation)

```bash
python3 results/screen_radeon_scan_balance.py "$adapted/model"
```
