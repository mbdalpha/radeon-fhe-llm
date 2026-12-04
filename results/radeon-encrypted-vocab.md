# Size a Radeon vocabulary projection

The Radeon client uses a dense 50,277-token vocabulary head. For a hidden vector `h`, the head multiplies every logit by the same positive factor `1 / RMS(h)`. Greedy selection therefore has the same mathematical ordering when the evaluator folds the channel gains into the head weights and omits the final RMS normalization. Raw logit margins still depend on that factor.

The full-vocabulary plaintext check used six real final-block fixture outputs and all 50,277 rows of the trained checkpoint. The two forms agreed within 6.40 × 10⁻¹⁴ after rescaling and selected the same token every time. The smallest top-two margin without RMS normalization was 0.00147. A second check compared 180 complex values from a mirror of the packed projection with the dense reference. Its largest discrepancy was 6.21 × 10⁻¹⁶. [Full-vocabulary check](radeon-full-vocab-plaintext.json) · [Sampled check and packing counts](radeon-encrypted-vocab-geometry.json)

## Compare the projection layouts

Start with the ring degree 65,536 evaluator and a head input at level 1. The count assumes 1,024 input channels, two active ciphertext modulus primes, and 32 baby steps per projection group. The input repeats across vocabulary tiles. The evaluator can share baby rotations when the projections use the same input and packing. The complex layout places one real-logit tile in each component and uses a conjugation to split a pair. [Baby-step giant-step reference](https://eprint.iacr.org/2018/244)

| Slots per ciphertext | Projection layout | Projections | Giant rotations | OpenCL groups | Encoded diagonals |
|---:|---|---:|---:|---:|---:|
| 8,192 | Real | 7 | 217 | 224 | 1.75 GiB |
| 8,192 | Complex pairs | 4 | 124 | 128 | 1 GiB |
| 32,768 | Real | 2 | 62 | 64 | 2 GiB |
| 32,768 | Complex pair | 1 | 31 | 32 | 1 GiB |

At 32,768 slots, the complex pair covers all vocabulary rows in one projection. The model counts one conjugation to obtain both real outputs and a 32 MiB OpenCL buffer for one diagonal group. Padding occupies unused lanes. A selector must exclude those lanes from the winner. The table counts projection work.

## Check the vocabulary projection on the Radeon

The RX 5700 XT evaluated one freshly encrypted trained final-block activation. It computed all 50,277 logits through 32 OpenCL groups. The test matched 8,388,608 modular residues against the CPU reference. After decryption, the largest logit error was 8.17 × 10⁻⁷ and the winning token matched the plaintext reference. The test selected the token after decryption. [Device measurements](radeon-vocabulary-device.json)

The implementation streams one encoded weight group at a time. It promotes the repeated hidden vector to the full slot count and uses unit-stride rotations. The evaluation uses keys with the full auxiliary modulus basis for Lattigo's hoisted rotation path. Apply the [device patch](radeon-vocabulary-device.patch) and set `RADEON_VOCABULARY_HEAD` and `RADEON_VOCABULARY_FIXTURE` to the head and final-block fixture. Run `TestRadeonVocabularyProjection` with the Radeon OpenCL device.

A balanced maximum over 50,277 valid logits has 16 comparison rounds. The level-1 projection leaves its output at level 0. Encrypted comparison therefore needs its own refresh and precision measurements. Autoregressive feedback then needs to select the original tied embedding row under encryption. The existing Blackwell implementation demonstrates these two stages with hybrid CKKS and TFHE on its own backend. [Blackwell encrypted feedback](perseus-blackwell.md#generate-with-encrypted-server-side-feedback) · [Perseus scheme switching](https://github.com/gladia-research-group/perseus#features)

### Produce the selector's packed scores directly

The vocabulary projection can return both score lanes in one complex ciphertext. It folds the channel gains and the selector's divisor of 64 into the public weights. One rescale brings the result to level zero at the selector's scale. The full score vector can then enter the selector without splitting and rejoining the lanes.

A plaintext replay of the projection's weight callback compared all 50,277 scores against the tournament's trained fixture. It selected token 247. The maximum absolute score error was 1.95 × 10⁻¹⁷, and every padding value was zero. This check covers the weights and lane layout. [Plaintext measurements](radeon-paired-score-handoff-plaintext.json)

The RX 5700 XT projected one freshly encrypted trained final-block activation into the selector's packed input. All 8,388,608 checked residues matched the CPU reference across 32 GPU groups. After decryption, the largest score error was 1.55 × 10⁻⁷ against a budget of 6.49 × 10⁻⁷, and the winner matched token 247. The test stopped at the score projection. [Device measurements](radeon-paired-score-handoff-device.json)

For the plaintext check, apply the vocabulary and embedding patches, then the [paired score patch](radeon-paired-score-handoff.patch). For the device check, prepare the [mixed-context evaluator](#produce-feedback-and-a-compact-reply-from-all-encrypted-scores) and apply the paired score patch. Export the score fixture with the coefficient screen below. Set `RADEON_VOCABULARY_HEAD`, `RADEON_VOCABULARY_FIXTURE`, and `RADEON_SELECTOR_GAIN_FIXTURE`. Run `TestPairedScoreHandoffFixture` to replay the plaintext check. Set `RADEON_PAIRED_SCORE_HANDOFF_REPORT` and run `TestRadeonPairedScoreHandoff` for the device check.

## Screen a comparison-free selector

CutMax repeatedly centers and rescales logits, raises them to an odd power, and normalizes the final weights. The replay uses exact floating-point square roots and normalization on four synthetic score vectors of length 50,277. It excludes padding before computing any moments. One synthetic row uses the smallest margin observed in the six trained fixtures. [CutMax paper](https://arxiv.org/abs/2509.08383) · [Synthetic results](radeon-cutmax-controlled.json)

The published power-19, divisor-27 setting ranked the correct token first in all four cases after three iterations. On the synthetic row with the observed minimum margin, the total absolute error against the ideal one-hot was 0.723 after three iterations and 0.000220 after four. The power-19, divisor-5 setting concentrated faster in that case and raised the largest unscaled intermediate power to 3.67 × 10³¹. A CKKS implementation needs to scale the intermediate values before powering and validate the resulting variance and reciprocal ranges. The replay measures selection weights in plaintext.

The same power-19, divisor-27 setting ranked all six trained fixture tokens first after three iterations. The worst total absolute weight error was 0.0260 at that point and 3.93 × 10⁻¹⁴ after four iterations. The trained replay uses exact square roots and normalization in floating point. [Trained score results](radeon-cutmax-trained.json)

Run `python3 results/screen-radeon-cutmax.py` for the synthetic screen. Add `--head` and `--fixture` for the six trained score vectors that match the published digests.

### Test a fixed public scale

A common positive scale applied before each power preserves the exact normalized result. The next standardization cancels that scale. The range screen confirmed this identity on eight synthetic holdout rows. It then rounded selected operations to a fixed fractional grid.

The universal bound for standardized scores kept the input to the power small. All eight rows lost usable weight in the first round. Tighter caps and a scaled sum of squared deviations preserved all eight argmaxes through six rounds at 35 fractional bits. That profile still produced a power above 3,100 and a normalized squared sum above 6.2 × 10⁸. A calibration with a wider range of scores caused underflow again. These profiles give test ranges for a future circuit. The rounding model uses exact square roots and does not model CKKS encryption, key switching, or refresh errors. [Range results](radeon-cutmax-range.json)

Run `python3 results/screen-radeon-cutmax-range.py` to repeat the range screen.

### Pack the selector moments

The score sum and squared-score sum can share a complex rotation chain when their ciphertexts have matching scales and levels. After the reduction, the sum is in the real component and the squared sum is in the imaginary component. Both are repeated in every slot. The selector can derive the mean and variance from this pair.

The [layout check](check-radeon-selector-moments.py) uses 50,277 synthetic integer scores and zero padding. Fifteen cyclic rotations reproduce both exact sums in every slot. The result repeats with a period that fits the existing 1,024-slot refresh layout. The unreduced scores fail that periodicity check. [Layout results](radeon-selector-moment-layout.json)

A degree-1,024 CKKS test on the CPU computed and refreshed the packed mean and raw second moment. Both refresh layouts restored all 512 positions. The maximum complex error was 1.03 × 10⁻⁷ after the 16-slot refresh and 3.53 × 10⁻⁷ after the 512-slot refresh. The same sparse layout failed to preserve individual nonperiodic scores. [Ciphertext results and test parameters](radeon-selector-refresh.json)

At degree 65,536, the factored parameter generator returned identical modulus prime lists and depth 13 for refreshes at 1,024 and 32,768 slots. The 1,024-slot layout needs 27 rotation and conjugation keys. The 32,768-slot layout needs 39, including 20 that the smaller layout already uses. This check evaluated the parameter geometry. Apply the [test patch](radeon-selector-refresh-test.patch) to the [factored evaluator](radeon-5700xt.md#factor-the-tuned-refresh-transforms) and run `go -C ckks test -p 1 -v -count=1 -run '^TestSelector(RefreshGeometry|ScalarRefresh)$' .`.

The first 32,768-slot refresh on the RX 5700 XT preserved the winner in a synthetic score array. It missed the precision gate at slot zero, where the absolute error was about 4.51 × 10⁻⁵ against a limit of 2 × 10⁻⁵. The check stopped at the first failing slot, so this run provides no maximum error across the array. [Radeon attempt](radeon-selector-refresh.json)

A repeat checked all 32,768 outputs. The winner matched again at a margin of 0.00147, and the maximum error was 1.76 × 10⁻⁴. A total of 18,062 slots exceeded the error limit. The refresh took 26.35 seconds in this one diagnostic, excluding key setup and client checks. It completed 42 Radeon key-switch products and 54 GPU modulus-down conversions without fallback. [Repeat measurements](radeon-selector-refresh.json)

To repeat the diagnostic, use the [combined refresh and key mapping setup](radeon-modup.md#map-both-components-of-the-expanded-keys). Apply the [wide test patch](radeon-selector-wide-refresh-test.patch), set `RADEON_SELECTOR_WIDE_REPORT` to a report path in a private writable directory, and run `TestRadeonWideSelectorRefresh` with the patched Lattigo module. The test writes its result before reporting a precision failure.

#### Size an integer gain for the paired refresh

The two vocabulary lanes can share the real and imaginary parts of one ciphertext. For the six trained fixtures, the screen divided the logits by 64 and computed the packed CKKS plaintext coefficients. A 32-fold gain used at most 11.9% of the profile’s nominal message range. The calculation uses the default message ratio of 256 and the evaluator’s scale and first modulus. [Pinned Lattigo parameters](https://github.com/tuneinsight/lattigo/blob/v6.2.0/circuits/ckks/bootstrapping/parameters_literal.go) · [Coefficient measurements](radeon-wide-refresh-gain.json)

The smallest resulting top-two margin was 2.30 × 10⁻⁵. Leaving a comparison margin of 10⁻⁵ gives an error budget of 6.49 × 10⁻⁶ per logit. In a plaintext stress test, the unscaled error from the earlier real-slot refresh changed the result. With the error divided by 32, the four-stage sign amplification recovered the exact one-hot mask. The two-stage sign amplification still put substantial weight on other tokens. [Stress test](radeon-wide-refresh-gain.json)

Run the [coefficient screen](screen-radeon-wide-refresh-gain.py) with the public trained head and final-block fixture. Pass `--probe-out` to export the weakest-margin score row for the paired refresh test.

#### Verify the gain on one full vocabulary in CKKS

The Radeon refreshed both packed score lanes in one ciphertext at ring degree 65,536. Both arms used the same encrypted input and evaluation keys. The gain of 32 left the ciphertext level and scale intact before refresh. After decryption the test divided by the gain and checked all 50,277 logits and the padding. Both arms ranked token 247 first after decryption. Only gain 32 passed the error budget for a remaining 10⁻⁵ comparison margin. [Device measurements](radeon-paired-selector-refresh-gain.json)

| Gain | Maximum logit error | Maximum padding error | Full refresh |
|---|---:|---:|---:|
| 1 | 1.69 × 10⁻⁴ | 1.83 × 10⁻⁴ | 25.08 s |
| 32 | 4.80 × 10⁻⁶ | 4.64 × 10⁻⁶ | 24.71 s |

Both refreshes exercised 42 Radeon key-switch products and 54 modulus-down conversions without a CPU fallback in that path. The test ran gain 1 first and timed one refresh per gain. It measured the score error available to an encrypted selector.

Use the [combined refresh and key mapping setup](radeon-modup.md#map-both-components-of-the-expanded-keys) and the [paired gain test patch](radeon-paired-selector-refresh-gain-test.patch). Set `RADEON_SELECTOR_GAIN_FIXTURE` to the score file exported by `--probe-out` and `RADEON_SELECTOR_WIDE_GAIN_REPORT` to a report path in a writable directory with room for an 8 GB key mapping. Run `TestRadeonPairedSelectorRefreshGain` with the patched Lattigo module and Radeon OpenCL enabled.

#### Test encrypted vocabulary lane reduction

The test refreshed the 50,277 trained logits with gain 32, separated the two encrypted score lanes, and ran their pairwise comparison. The client checked all 32,768 resulting maxima and the lane weights after evaluation. It identified token 247 and a remaining margin of 2.25 × 10⁻⁵. The maximum absolute score error was 4.30 × 10⁻⁵, above the 2 × 10⁻⁵ gate. The diagnostic took 91.10 seconds after setup and included three refreshes with 126 Radeon key switches and 162 GPU modulus-down conversions. The result covers the lane reduction stage. [Device measurements](radeon-wide-lane-selection.json)

Use the same combined setup and score fixture. Apply the [league test patch](radeon-encrypted-selector-league-test.patch) and the [lane test patch](radeon-wide-lane-selection-test.patch). Set `RADEON_SELECTOR_WIDE_LANE_REPORT` and run `TestRadeonPairedVocabularyLaneSelection`.

The [rounded plaintext screen](radeon-lane-gain-screen.json) compared the 17,509 valid pairs and passed the remaining 15,259 left-lane scores through. With comparison gain 128 and two amplification stages, the winner stayed the same in all four cases. The stress cases placed the runner-up in the opposite lane of the winning column and applied opposing perturbations of up to 4.80 × 10⁻⁶ to the top two scores. The largest gained comparison input stayed in the polynomial's domain. Run `python3 results/screen-radeon-lane-gain.py --fixture "$scores"` with the exported score fixture and NumPy installed.

The gained Radeon circuit bypassed the unpaired slots, amplified the pairwise differences by 128, and used the medium polynomial composition. On the same trained score fixture it identified token 247 and passed the precision gate. The maximum absolute output error was 4.66 × 10⁻⁶ over valid pairs and 4.51 × 10⁻⁶ over unpaired slots. The remaining margin was 2.51 × 10⁻⁵. This run took 82.46 seconds after setup and used the same three refreshes as the earlier circuit. Each circuit ran once. The measurement combines the changed padding, gain, and polynomial composition. [Gained lane reduction measurements](radeon-wide-lane-gained.json)

Use the same combined setup, league patch, and score fixture with the [gained lane test patch](radeon-wide-lane-gained-test.patch). Set `RADEON_SELECTOR_WIDE_LANE_GAINED_REPORT` and run `TestRadeonGainedVocabularyLaneSelection`.

#### Evaluate the first packed group on the Radeon

The evaluator carried the encrypted lane maxima into 16,384 adjacent binary groups. It compared each sibling pair, then used the encrypted gate to combine their scores. The client verified all group score slots, recovered token 247 through the two comparison stages, and measured a remaining margin of 2.18 × 10⁻⁵. The maximum group score error was 5.98 × 10⁻⁶. The group stage took 57.14 seconds in this diagnostic, including two additional refreshes after the lane reduction. [Device measurements](radeon-wide-first-group.json)

Use the same combined setup, league patch, and score fixture with the [first packed group test patch](radeon-wide-first-group-test.patch). Set `RADEON_SELECTOR_WIDE_FIRST_GROUP_REPORT` and run `TestRadeonFirstPackedVocabularyGroup`.

### Group the vocabulary scores

The [grouped screen](screen-radeon-grouped-cutmax.py) used eight synthetic 50,277-score arrays, a 35-fractional-bit grid, and exact square root and division. With groups of 128, the four-round local and four-round final configuration picked 6 of 8 winners. Supplying the exact maximum from each group to the final stage picked the correct group in all eight cases. Twelve local rounds still picked 6 of 8 winners because residual weight on other tokens shifted the weighted finalist scores.

Raising the weights to the fourth power before the final normalization in each stage recovered all eight winners with four local and four final rounds. The worst sum of absolute differences from the intended one-hot weights was still 0.998. It fell to 4.07 × 10⁻¹⁰ with twelve local and four final rounds. Those configurations require sequential rounds, and the simulation measured neither ciphertext precision nor runtime. [Grouped screen results](radeon-grouped-cutmax.json)

### Carry an encrypted comparison result into an embedding

The CPU circuit tests eight candidates in one ciphertext. It packs every pairwise difference, applies a sign polynomial, and multiplies each token's comparison results to obtain its selection weight. The evaluator applies those encrypted weights to a public embedding. The client decrypts only for verification after evaluation. [Related hierarchical argmax research](https://petsymposium.org/popets/2026/popets-2026-0010.php)

The test uses ring degree 1,024 and evaluates eight degree-15 polynomials with two CKKS refreshes per case. Among the three synthetic rows with top-two margins between 0.00147 and 0.25, the worst selection-weight error against the one-hot target was 1.46 × 10⁻¹⁰ in total absolute distance. The worst error across the eight embedding channels was 2.66 × 10⁻¹¹. The 10⁻⁵ margin control ranked the correct token first but spread weight across tokens, causing an embedding error of 0.164. The experimental parameters cover public fixtures. [Results and parameters](radeon-encrypted-selector-league.json)

A matched CPU test used a Fejér approximation to amplify small differences before the degree-15 stages. Two degree-63 stages and two degree-15 stages cut comparison depth from 32 to 20 and halved the refresh count to one. This profile passed the three rows with margins of at least 0.00147. Four degree-63 stages and two degree-15 stages used two refreshes and passed all four rows, including the 10⁻⁵ control. Its worst embedding error was 1.95 × 10⁻¹¹. The comparison reused the evaluation keys and measures precision and refresh counts on eight candidates. [Matched composition results](radeon-encrypted-selector-compositions.json)

Apply the [CPU test patch](radeon-encrypted-selector-league-test.patch) to the base checkout and run `go -C ckks test -p 1 -v -count=1 -run '^TestEncryptedLeagueFeedback$' .` to compare all three profiles. Set `RADEON_LEAGUE_REPORT` to write the measurements to a JSON file.

### Arrange comparisons across the full vocabulary

The layout pairs the two vocabulary lanes and then merges groups of candidates. A merge compares each child score against its peers and multiplies the comparison weights in each child. Repeated slots from early merges make room for larger groups later. Selection weights from the merges combine into one mask in the original token order. [Hierarchical argmax research](https://petsymposium.org/popets/2026/popets-2026-0010.php)

| Merge layout | Sequential comparison waves | Peer transpose rotations |
|---|---:|---:|
| Binary | 16 | 30 |
| Groups of up to 16 | 7 | 34 |
| Groups of up to 128 | 6 | 48 |

The wave counts include the lane pair. The rotation counts cover the peer transpose inside the groups. The layout check verifies the baby-step giant-step transpose in every slot. Other rotations, refreshes, and arithmetic are outside the rotation column. These are counts from a plaintext layout check.

The 128-way layout returned the exact one-hot mask on all five synthetic 50,277-score vectors with 35-bit rounding and four stages of sign amplification. Using two amplification stages left almost half the mass off target in the two closest cases. In a separate control within the same screen, weighting signed group scores allowed a tied losing group to outrank the true winner. Shifting the scores into a nonnegative range recovered the winner. Ciphertext accuracy remains to be measured. [Synthetic results](radeon-hierarchical-selector-synthetic.json)

Run `python3 results/screen-radeon-hierarchical-selector.py` with NumPy installed to repeat the screen.

With the adapted checkpoint's tied head and final-block fixture, the five-level hierarchy with four amplification stages reproduced the expected token on all six recorded activations in the rounded plaintext screen. The same layout with two amplification stages selected the expected token in five rows, and its worst mask L1 error was 1.61. The full-width screen evaluates the layout and comparison polynomials without ciphertext refresh or noise. Pass `--head` and `--fixture` to the same script to include these rows. [Trained score screen](radeon-hierarchical-selector-trained.json)

#### Verify a packed merge in CKKS

The CPU test packed two independent groups of sixteen scores into 512 slots. Ten peer transpose rotations placed the comparison inputs. The corrected circuit reproduced the winner masks with a maximum absolute error of 7.67 × 10⁻¹⁰ and the group maxima with an error of 3.63 × 10⁻¹⁰. The test used ring degree 1,024 and three refreshes. [Encrypted merge measurements](radeon-packed-hierarchical-merge.json)

The failing control marked the final comparison polynomial as even-only. The evaluator kept the constant 0.5 and skipped the odd terms, so each product over sixteen peers gave a weight near 2⁻¹⁶. Preserving both parities recovered the expected winner masks. [Pinned polynomial evaluator](https://github.com/tuneinsight/lattigo/blob/v6.2.0/circuits/common/polynomial/polynomial_evaluator.go)

Apply the [league test patch](radeon-encrypted-selector-league-test.patch) and the [packed merge test patch](radeon-packed-hierarchical-merge-test.patch). Run `go -C ckks test -p 1 -v -count=1 -run '^TestPackedHierarchicalMerge$' .`.

The same layout also carried two encrypted group maxima into a second comparison. The circuit broadcast the winning group weight and multiplied it by the local winner weights. Across two fresh-key CPU runs on 32 synthetic candidates, both runs selected candidate 25 with a maximum final weight error of 1.96 × 10⁻⁹. The closest scores within a group differed by 1.00 × 10⁻⁵, and the two group winners differed by 1.25 × 10⁻⁵. The group stage and final stage used three refreshes each. Run `TestPackedHierarchyFeedsParentSelection` with the same patches and set `RADEON_PACKED_PARENT_REPORT` to save a JSON result. [Two-stage measurements](radeon-packed-hierarchy-parent.json)

#### Carry a paired encrypted score vector through the hierarchy

The CPU circuit split one encrypted complex vector into two real score lanes, compared each pair of scores, then reduced the packed slots through groups of 2, 2, 4, 16, and 2. A balanced product combined the local weights with the lane weights into two encrypted masks. The client verified all 1,024 mask slots, including padding. Both fresh-key trials selected token 723 from 786 synthetic candidates, with a top-two margin of 10⁻⁵ and a worst mask L1 error of 1.84 × 10⁻⁸. [Paired hierarchy measurements](radeon-paired-packed-hierarchy.json)

The circuit applied a positive offset during weighted score reductions and removed it before refreshing a group maximum. Reserving extra levels and balancing the mask product eliminated refreshes during mask construction and left two levels for feedback. The forward selection still took 21 refreshes on this public, small-ring test. The full-width Radeon refresh measurements above cover one refresh at ring degree 65,536. Running this selector at full vocabulary width remains open.

Apply the [league test patch](radeon-encrypted-selector-league-test.patch) and the [paired hierarchy test patch](radeon-paired-packed-hierarchy-test.patch). Run `go -C ckks test -p 1 -v -count=1 -run '^TestPairedPackedVocabularyHierarchy$' .` and set `RADEON_PAIRED_PACKED_HIERARCHY_REPORT` to save a JSON report.

#### Halve active slots after each group comparison

The opposite-half layout pairs a slot with the corresponding slot in the other half. Averaging the two encrypted copies of each group maximum makes the vector periodic with half as many active slots. The evaluator stores the local gate ciphertexts and expands them back to their original columns when it combines the final mask. In two fresh-key CPU runs on 786 synthetic scores, the active slot count fell from 512 to 1, and both runs returned token 723 at a top-two margin of 2.30 × 10⁻⁵. The worst final mask L1 error was 1.76 × 10⁻⁸. The final masks retained one level for feedback. Both runs reused a full-slot context for all 19 refreshes. [CPU measurements](radeon-opposite-half.json)

The mixed-context run used a 32-slot refresh context for the last ten refreshes. It returned the same token with a final mask L1 error of 1.72 × 10⁻⁸. This verifies the handoff between refresh contexts on the CPU. The mixed run holds both sets of evaluation keys. [CPU measurements](radeon-opposite-half.json)

Apply the [league test patch](radeon-encrypted-selector-league-test.patch) and the [opposite-half test patch](radeon-opposite-half-test.patch). Set `RADEON_OPPOSITE_HALF_REPORT` and run `TestOppositeHalfEncryptedTournament`. Set `RADEON_OPPOSITE_HALF_SPARSE=1` to exercise the mixed contexts.

The first full-width Radeon run carried all 50,277 trained logits through every fold and selected the expected token 247. The maximum absolute group score error was 4.93 × 10⁻⁶. The final level-one mask had L1 error 9.87 × 10⁻⁴ and exceeded its 2 × 10⁻⁴ gate. The diagnostic took 949.14 seconds after setup and used 33 refreshes with a single full-slot context. [First full tournament measurements](radeon-wide-opposite-half.json)

Use the [combined refresh and key mapping setup](radeon-modup.md#map-both-components-of-the-expanded-keys), the league patch, and the [full-width opposite-half test patch](radeon-wide-opposite-half-test.patch). Set `RADEON_SELECTOR_GAIN_FIXTURE` to the exported score fixture and `RADEON_SELECTOR_WIDE_HALF_REPORT` to a report path. Run `TestRadeonOppositeHalfFullVocabulary` with Radeon OpenCL and the patched Lattigo module.

#### Retain precision through the mask product

A degree-65,536 CPU check used the same two encrypted Boolean factors with and without an integer scale lift. Multiplying the encrypted coefficients and their scale by 256 preserved their decoded values. The added L1 error from the last ciphertext multiplication fell from 4.89 × 10⁻⁴ to 7.47 × 10⁻⁹. The factor error was 4.45 × 10⁻⁴ in both arms. [Final product measurements](radeon-mask-root-scale.json)

A second CPU check combined 16 exact encrypted Boolean factors using the full two-lane mask layout. The original product's L1 error was 9.89 × 10⁻⁴. Doubling each ciphertext and its scale before the balanced product reduced the error to 4.59 × 10⁻⁷. The output retained level one and had scale near 2⁵¹. This reproduces the size of the first full tournament's mask error using exact gates. [Matched full-degree mask measurements](radeon-matched-full-mask-scale.json)

Use the combined refresh and key mapping setup. Apply the [last product test patch](radeon-mask-root-scale-test.patch) or the [matched full-mask test patch](radeon-matched-full-mask-scale-test.patch). Run `TestMaskRootScale` or `TestMatchedFullWidthMaskProduct` using the patched Lattigo module. Set `RADEON_MASK_ROOT_SCALE_REPORT` or `RADEON_MASK_PRECISION_REPORT` to save a report.

#### Produce feedback and a compact reply from all encrypted scores

The RX 5700 XT selected token 247 from one encrypted fixture of 50,277 trained scores. The same comparison ciphertexts fed both mask products. The original product's L1 error was 9.86 × 10⁻⁴. Lifting the scale reduced it to 1.08 × 10⁻⁶, below the 2 × 10⁻⁴ gate. The maximum group score error was 4.87 × 10⁻⁶. [Device measurements](radeon-wide-mixed-feedback.json)

The evaluator used the lifted mask to compute the tied 1,024-channel embedding and a 131,390-byte reply under the separate reply key. Both outputs were complete before test decryption. The compact reply decoded to token 247. The feedback embedding had a maximum absolute error of 1.08 × 10⁻⁶ and a relative RMS error of 2.05 × 10⁻⁵. This check starts with encrypted scores, and the client and evaluator run in one test process.

The tournament took 766.39 seconds, including both mask products and excluding key setup and output projections. It used 13 refreshes in the 32,768-slot context and 20 in the 1,024-slot context. Both shared one 9.07 GB key mapping. The subsequent embedding and reply computation took 68.87 and 0.39 seconds. The test ran once on public inputs.

Prepare the [factored evaluator and the lifted-scale feedback patch](#check-the-one-rescale-projection-at-the-lifted-mask-scale). Apply the [league test patch](radeon-encrypted-selector-league-test.patch), [compact reply test patch](radeon-token-reply-test.patch), and [mixed-context test patch](radeon-wide-mixed-feedback-test.patch). Export the score fixture with the [coefficient screen](#size-an-integer-gain-for-the-paired-refresh). Set `RADEON_VOCABULARY_HEAD` to the same client head and run the test with the patched Lattigo module.

```bash
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=6GiB \
	RADEON_VOCABULARY_HEAD="$reference/client-head.bin" \
	RADEON_SELECTOR_GAIN_FIXTURE="$run/tightest-score-fixture.bin" \
	RADEON_SELECTOR_WIDE_MIXED_REPORT="$PWD/radeon-wide-mixed-feedback.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 -timeout 32m \
	-modfile "$build/trained.mod" -run '^TestRadeonMixedContextFullVocabulary$' .
```

#### Screen shorter comparisons at fixed gains

The plaintext replay applies the full opposite-half tournament to all six trained score rows. It lowers each reference winner by up to 6 × 10⁻⁶ and raises every other score by the same amount. The replay uses the same fixed gains for every row and checks each comparison input against the polynomial interval `[-1, 1]`.

Using one degree-63 amplification polynomial at every stage met the mask error limit on four of six stressed rows. The selected schedule keeps two degree-63 polynomials at three wide stages and the final two-score comparison. It uses one at the other 12 stages, with fixed gains of 128, 256, or 512. All six stressed rows passed. The largest gained difference was 0.673, and the worst stage score error was 1.05 × 10⁻⁵. The existing circuit's worst stage score error was 3.06 × 10⁻⁷ in the same replay. These are float64 results. They measure comparisons and score perturbation, and omit ciphertext noise and refresh. [Schedule and cases](radeon-short-comparisons-screen.json)

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-short-comparisons.py \
	--head "$reference/client-head.bin" --fixture "$reference/pbd430a-block-23.bin"
```

#### Verify the shorter comparisons on the Radeon

The shorter schedule selected token 247 from the same 50,277 encrypted scores as the [trained recurrent feedback control](#connect-the-encrypted-vocabulary-to-the-recurrent-block). The RX 5700 XT ran 28 selector refreshes, down from 33. Selector time fell from 770.57 to 658.29 seconds in one sequential run per schedule. Both timers include mask construction and exclude key setup, vocabulary projection, and feedback. The timing difference describes this pair of runs. [Control measurements](radeon-projected-recurrent-feedback.json) · [Shorter schedule measurements](radeon-short-comparisons-device.json)

The worst absolute score error was 1.19 × 10⁻⁵. The final mask L1 error was 1.26 × 10⁻⁶. The compact reply and encrypted embedding passed their checks. The first recurrent block matched all 20,480 checked values within their tolerances, and its final output retained one level for the next vocabulary projection.

Prepare the trained recurrent feedback control and apply the [shorter comparison patch](radeon-short-comparisons-device-test.patch). Keep the same fixtures, patched Lattigo module, and OpenCL settings. Run `TestRadeonProjectedShortComparisons`.

#### Size rotation keys for the wide comparisons

The shorter selector's first five comparison folds use rotations from 1,024 to 16,384 slots. The measured fold schedule places those rotations at levels 3, 7, or 12, below the residual profile's maximum level of 13. A reduced-ring check serialized and expanded trimmed keys at the required levels. At degree 1,024, both key versions produced the expected encrypted rotations. The largest decrypted error was below 2 × 10⁻⁶.

Serialization at degree 65,536 confirmed a saving of 96,470,720 bytes across the five individual keys. Both key versions read back and rotated all 32,768 slots at the scheduled levels. The largest decrypted error was 2.05 × 10⁻⁷. The complete request saves 94,373,536 bytes in the [wire calculation](#size-the-autonomous-request) because the model's key plan retains level 13 for the rotation by 1,024 slots. The candidate patch uses the same plan in the client and evaluator. Apply it after the [shorter autonomous profile](radeon-autonomous-short-profile.patch). The full-model comparison with these keys awaits the device test. [Wire sizes and rotation checks](radeon-autonomous-rotation-key-trim.json) · [Candidate patch](radeon-autonomous-rotation-key-trim.patch)

```bash
run=$(mktemp -d)
python3 results/plan-radeon-selector-refresh.py | \
	jq --slurpfile profiles results/radeon-factored-moduli.json '
	($profiles[0].parameters[] | select(.name == "factored_14_prime").residual) as $p |
	{degree: pow(2; $p.log_n), q: $p.q, p: $p.p,
	 plan: [.shorter_replay.stages[1:6][] | {offset: (.active_slots / 2),
	 input_level: (if .input_refresh then ($p.q | length) - 2 else .input_level end)}]}
	' > "$run/rotation-key-fixture.json"
go -C ckks run ../results/check-radeon-rotation-key-trim.go -check-target "$run/rotation-key-fixture.json"
```

#### Plan earlier refreshes for folded scores

The [level planner](plan-radeon-selector-refresh.py) reproduces the measured refresh count at every fold of both Radeon selectors. It also reproduces all 15 fold output levels when given the shorter run's test log. The planner tracks the level on the scores that enter a fold and on the comparison weight. The lower of these two levels determines the budget for computing the next group score.

The proposed schedule refreshes the folded scores at level three before comparison stages 7, 9, 11, and 13. Stage 0 is the vocabulary lane comparison. Earlier refreshes leave more levels for both the weight and the score that feeds the next fold. The plan retains the published gains and polynomials. It predicts 11 wide and 15 sparse refreshes, two fewer sparse refreshes than the measured shorter selector. Encrypted precision and runtime for this schedule await measurement.

The planner counts the eligible 32-slot refreshes. A one-level fold keeps the same minimum refresh counts under the modeled schedule.

```bash
python3 results/plan-radeon-selector-refresh.py
```

#### Combine the polish polynomials at one stage

The binary selector applies two degree-15 polynomials after amplification. One odd degree-31 Chebyshev fit at stage 4, with the lane comparison numbered 0, passed all 24 float64 cases. The replay uses six calibration rows and two additional rows at three perturbation strengths. The worst stage score error was 1.05 × 10⁻⁵ and the final mask L1 error was at most 8.11 × 10⁻⁵. Applying the same fit to all 16 comparisons exceeded the mask limit in all 24 cases.

An isolated CPU CKKS check encrypted 512 sampled post-amplification values at degree 1,024 with three fresh keys. The combined gate retained level 8 with a maximum absolute error of 7.80 × 10⁻⁸ against its float64 polynomial. The two-polynomial gate retained level 5. The level planner predicts 10 wide and 16 sparse refreshes for the one-stage replacement and 11 wide and 15 sparse refreshes for the earlier refresh plan. Radeon timing and precision for the full selector await measurement. [Screen and CPU measurements](radeon-combined-polish.json)

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-combined-polish.py "$scores_npz"
```

The replay reads arrays named `calibration` and `heldout` with 50,277 normalized vocabulary scores per row. The original scores and the two additional recurrent rows use the same divisor of 64.

#### Compare four candidates in one packed wave

Each group of four splits into two pairs. The circuit evaluates all six comparisons together. It weights each candidate by its probability of winning its pair and its weighted probability of beating either candidate from the other pair. The four weights sum to one. Four equal scores receive weights of one quarter each. Multiplying the three comparison weights for each candidate gives a total group weight of one half in the same tie control.

The packed layout uses twice the current active slot count for one wave. One binary fold first reduces the active count to 16,384, so every later four-candidate wave fits within the 32,768-slot ciphertext. Including the initial comparison between vocabulary lanes, the plaintext replay uses nine sequential comparison waves. The binary layout uses sixteen.

Both layouts met the score and final mask limits on all six trained rows, including the 6 × 10⁻⁶ perturbation per logit. The largest stage score error for the paired four-candidate layout was 4.02 × 10⁻⁷. The direct product of peer weights missed the score limit on three rows. This float64 test checks the packing and weighted comparison arithmetic. CKKS precision and wall-clock latency require separate measurements. [Comparison waves and score checks](radeon-four-candidate-fold-screen.json)

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-four-candidate-fold.py \
	--head "$reference/client-head.bin" --fixture "$reference/pbd430a-block-23.bin"
```

#### Calibrate the packed comparisons

The calibrated schedule uses one degree-15 polishing polynomial in its first three waves and two in the remaining waves. Five of the later waves use one degree-63 amplification polynomial. The schedule uses 28 polynomial evaluations across the nine waves.

All six trained rows met both precision limits at every stress level. With the 6 × 10⁻⁶ perturbation per logit, the largest stage score error was 9.83 × 10⁻⁶ and the largest mask L1 error was 3.76 × 10⁻¹². The replay uses float64 arithmetic. Encrypted precision and Radeon runtime await measurement. [Calibrated profile and score checks](radeon-calibrated-four-candidate-screen.json)

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-four-candidate-fold.py --calibrated \
	--head "$reference/client-head.bin" --fixture "$reference/pbd430a-block-23.bin"
```

#### Route adjacent comparisons at the same level

The four-candidate fold applies the even-quarter and odd-quarter masks at the same CKKS level. It adds the bracket terms at the product scale before rescaling. Adding the terms after rescaling introduced a bias tied to the modulus prime.

The CPU test started from 256 trained group scores after five plaintext waves. The last four waves used nine CKKS refreshes with the reference routing and eight with parallel routing. Both selected group 247 and passed the precision limits. The parallel routing retained one level for feedback. The earlier mask factors were encrypted unit placeholders. [CPU measurements](radeon-packed-selector-late-cpu.json)

The [level planner](plan-radeon-packed-selector-refresh.py) predicts 19 refreshes for all nine waves with parallel routing, compared with 20 for the reference. The full-vocabulary Radeon result awaits measurement.

```bash
python3 results/plan-radeon-packed-selector-refresh.py
```

#### Switch a periodic mask subtree to a smaller ring

The CPU test built four exact Boolean gates from the trained score fixture. The gates repeat with at most 128 slots. It evaluated their product at degree 65,536 or switched the gates to degree 16,384, multiplied them there, and switched the product back. The packed variant put two real gates in each complex ciphertext, then recovered them with conjugation in the smaller ring. All three arms selected token 247. The final masks retained one level for the embedding projection and had L1 error below 1.14 × 10⁻⁴. [Timings and decrypted checks](radeon-ring-switch-mask.json)

| CPU mask subtree | Warm median | Range across five rounds |
|---|---:|---:|
| Degree 65,536 throughout | 193.2 ms | 179.9–243.0 ms |
| Four down-switches and one up-switch | 333.6 ms | 312.7–377.8 ms |
| Two packed down-switches and one up-switch | 229.0 ms | 215.2–254.0 ms |

The timer covers preparation, multiplication, and any switches. The test uses one CPU worker, rotates the arm order, and verifies identical ciphertext outputs across repeated measurements within each arm. Packing reduced the median down-switch phase from 249.9 to 121.2 ms. The packed arm finished sooner than the original ring in two of five rounds, and its median was 35.9 ms higher. [Raw timing records](radeon-ring-switch-mask.json)

The smaller ring uses an independent weight-192 secret and a QP modulus of about 335 bits. The pinned ordinary-RLWE table lists a 353-bit bound at that degree and secret weight. The joint security of the bidirectional switching keys needs separate analysis. [Pinned parameter table](https://github.com/jdumezy/rlwe-params/blob/2eb0e137e2874b03167956eeeb32d34632be41fe/tables/128bits_security.md)

Apply the [mask subtree test patch](radeon-ring-switch-mask-test.patch) to the base checkout. Set `RADEON_SELECTOR_GAIN_FIXTURE` to the trained score fixture and `RADEON_SELECTOR_MASK_RING_REPORT` to an output path. Run `TestRadeonMaskSubtreeRingSwitchCPU` with one Go worker.

#### Share evaluation keys across refresh contexts

The CPU tournament used a single set of evaluation keys for the 512-slot and 32-slot refresh contexts. The two contexts had identical bootstrap moduli and used the same secret. Setup generated the small context's missing rotation keys before either evaluator started. The encrypted tournament still returned token 723, and the final mask L1 error was 1.79 × 10⁻⁸. The shared serialized key set occupied 73.84 MB. The two separate sets occupied 56.62 MB and 49.24 MB in the earlier mixed-context run. [Shared CPU keys](radeon-opposite-half-shared-keys.json) · [Separate CPU keys](radeon-opposite-half.json)

The factored degree-65,536 planner reproduced the measured 8.00 GB full-width coefficient mapping. The 1,024-slot context used the same bootstrap moduli and shared 20 rotation keys with the full-width plan. Its calculated combined mapping is 9.07 GB with reuse and 13.25 GB with separate keys. The following test verifies the combined mapping. [Full-degree key plans](radeon-sparse-refresh-plan.json)

Apply the [shared keys test patch](radeon-opposite-half-shared-keys-test.patch) after the opposite-half patch and set `RADEON_OPPOSITE_HALF_SPARSE=shared` for the CPU check. To calculate the full-degree plan, use the [combined refresh and key mapping setup](radeon-modup.md#map-both-components-of-the-expanded-keys) and the [key plan test patch](radeon-sparse-refresh-plan-test.patch). Run `TestSparseRefreshPlanStorage` with `RADEON_SPARSE_REFRESH_PLAN_REPORT` set.

#### Time the sparse refresh on the Radeon

The two degree-65,536 evaluators shared one 9.07 GB coefficient mapping and refreshed the same encrypted periodic vector of 1,024 trained group scores. The test excluded the first warm-up pair and alternated which context ran first. The timer covered gain, refresh, and restoration of the input scale. Key setup and client checks ran outside it. [Matched Radeon measurements](radeon-shared-sparse-refresh.json)

| Refresh context | Median of five timed samples | Range | GPU key switches | GPU modulus-down conversions |
|---|---:|---:|---:|---:|
| 32,768 slots | 24.43 s | 23.88–25.85 s | 42 | 54 |
| 1,024 slots | 15.52 s | 15.38–16.19 s | 22 | 34 |

The sparse context finished sooner in all five timed pairs. The median paired reduction was 36.6%. The maximum absolute score error was 1.68 × 10⁻⁷ in the full-width context and 3.16 × 10⁻⁸ in the sparse context. The timing covers one refresh of folded scores. The mixed-context tournament above verifies the full selector in a separate run.

Use the combined refresh and key mapping setup and apply the [Radeon sparse refresh test patch](radeon-shared-sparse-refresh-test.patch). Set `RADEON_SELECTOR_GAIN_FIXTURE` to the exported score fixture and `RADEON_MATCHED_SPARSE_GPU_REPORT` to a report path. Run `TestRadeonSharedSparseRefresh`.

#### Measure the cost of cold refresh keys

The RX 5700 XT refreshed the same trained score ciphertext using the same full-width evaluator and keys in both cache conditions. After a warm-up pair, the benchmark alternated the order for five timed pairs. Each arm ran 42 GPU key switches and 54 GPU modulus-down conversions. The ciphertexts matched byte for byte within every pair. [Measured pairs](radeon-mapped-selector-cache.json)

| Key cache | Median refresh | Range | Storage read per refresh |
|---|---:|---:|---:|
| Cold | 27.565 s | 26.897–32.422 s | 7.250–7.822 GB |
| Warm | 23.951 s | 23.626–29.028 s | 0–1.030 GB |

The warm cache finished sooner in all five pairs. The median paired reduction was 3.428 seconds, or 12.64%. The timer excludes eviction and key setup. This measures a single full-width refresh on a host with file-backed evaluation keys. The full generation run has a different mix of refresh widths and cache states.

Apply the [cache benchmark patch](radeon-mapped-selector-cache.patch) after the sparse refresh test patch. Use the same environment variables and run `TestRadeonMappedSelectorCache`. Write the report to a directory on the filesystem you intend to test. The benchmark creates and evicts its own file-backed key mapping.

#### Use a narrower context for the final selector rounds

The recorded tournament has ten refreshes whose inputs use 32 slots or fewer. A 32-slot context can serve those rounds. At ring degree 65,536, the DFT planner reproduced the measured 1,024-slot GPU counts. It yields the following counts for the two layouts. [Operation counts and key mapping](radeon-tail-refresh-plan.json)

| Context slots | GPU giant-step key switches | CPU baby-step key switches | GPU modulus-down conversions |
|---|---:|---:|---:|
| 1,024 | 22 | 18 | 34 |
| 32 | 10 | 8 | 22 |

Adding the third context increases the shared coefficient mapping by 289 MB. In the recorded schedule, sending the last ten of 33 refreshes through it would remove 120 GPU key switches and 120 GPU modulus-down conversions.

A matched CPU test refreshed the same encrypted trained group scores in 128-slot and 32-slot contexts at ring degree 1,024. Each context recovered all 32 scores within 8.6 × 10⁻⁹ of the reference. [CPU precision measurements](radeon-tail-refresh-cpu.json)

At ring degree 65,536, the RX 5700 XT tested both contexts on the same encrypted 32-score vector with a shared 9.36 GB key mapping. The first pair warmed up the contexts. The five timed pairs alternated which context ran first. The timer covered gain, refresh, and restoration of the input scale. Setup and client checks ran outside it. [Matched Radeon measurements](radeon-tail-refresh-device.json)

| Refresh context | Median time | Range across five pairs | Maximum score error |
|---|---:|---:|---:|
| 1,024 slots | 13.72 s | 13.49–14.46 s | 1.15 × 10⁻⁸ |
| 32 slots | 12.83 s | 12.48–12.95 s | 1.00 × 10⁻⁸ |

The 32-slot context finished sooner in all five pairs. The median paired reduction was 7.49%. Hardware counters matched the predicted key-switch and modulus-down counts above. The comparison measures a single refresh of periodic scores. The effect inside a complete selector remains open.

Apply the [shared key plan patch](radeon-sparse-refresh-plan-test.patch), the shared Radeon test patch above, and the [tail context test patch](radeon-tail-refresh-test.patch) to the combined evaluator. Set `RADEON_SELECTOR_GAIN_FIXTURE` and run `TestTailRefreshPlan` and `TestTailRefreshPreservesTrainedScores`. Set `RADEON_TAIL_REFRESH_GPU_REPORT` to run `TestRadeonTailSparseRefresh` on the Radeon.

The parallel-routing plan assigns four of its 19 refreshes to inputs with 32 slots or fewer. A reduced-ring CPU test used the same expanded keys for the 128-slot and 32-slot contexts. Both arms selected group 55 and retained one level for feedback. The test began with 64 folded scores and used encrypted unit factors for the earlier masks.

At degree 65,536, the plan removes 48 GPU key switches and 48 GPU modulus-down conversions. The 32-slot context adds two rotation keys and 289 MB to the shared mapping. The complete Radeon comparison awaits measurement. [CPU check and full-degree counts](radeon-routed-narrow-tail-cpu.json)

A separate reduced-ring check ran the final four comparison waves on 256 folded scores from each of the two archived autonomous replies. The first five waves used floating point. The test substituted encrypted unit factors for their masks. Both routing plans selected the expected group for both replies, including the cases with a 6 × 10⁻⁶ perturbation per score. The parallel routing used eight refreshes per case and left one level for feedback. The reference used nine refreshes. The largest parallel score error was 5.28 × 10⁻⁶. Full-vocabulary Radeon timing remains open. [Archived-reply results](radeon-routed-narrow-tail-cpu.json)

#### Preserve complementary comparisons in the four-candidate fold

The four-candidate bracket needs each opposite pair of comparison weights to sum to one. The original fold evaluates both directions independently. On a synthetic tie after CKKS refresh, the two weights could sum to a value more than 0.002 away from one. The corrected fold isolates the opposite comparisons, halves and repeats them in both packed halves, and subtracts the rotation to the opposite quarter. Adding 0.5 gives opposing weights that sum to one in exact arithmetic. The extra mask runs at the same CKKS level as the adjacent masks.

The isolated fold checked 256 physical output slots per arm at ring degree 1,024 using five fresh keys. The original implementation exceeded the 2 × 10⁻⁴ group weight sum tolerance in three trials. The correction passed all five, with a worst error of 1.31 × 10⁻⁶. Both arms used three refreshes and retained levels three for scores and five for weights. With the correction, the four archived tail cases also passed with their previous refresh counts and mask levels. The full-vocabulary Radeon check is pending. [CPU measurements](radeon-four-candidate-complements.json)

## Pack the embedding feedback

The feedback input consists of two aligned lanes of selection weights. Pack them into the real and imaginary parts. For each token pair, encode the first embedding weight as the real component and the negative of the second as the imaginary component. Taking the real part after multiplication adds both weighted embeddings.

Each shift feeds the token at the shifted slot into the output channel at the destination slot modulo 1,024. Across all 1,024 shifts and 32 tiles, each token contributes once to every channel. Sum across the tiles with five cyclic rotations and retain the 1,024-channel result. Padding has zero embedding weights. The selector still needs to exclude padding when it chooses a token.

The plaintext replay checked 7,168 channels from the tied embedding table. The cases include both lane boundaries, weights in both lanes at the same slot, and mass in padding slots. The largest error against direct table multiplication was 6.94 × 10⁻¹⁸. The modeled feedback path uses 32 diagonal groups and one conjugation before the tile sum. Ciphertext accuracy and feedback into the next model block require separate checks. [Replay results](radeon-embedding-feedback-layout.json)

The RX 5700 XT evaluated three encrypted weight fixtures through the trained tied embedding. Each case matched all 12,582,912 modular residues against the CPU arithmetic. Two cases exceeded the 2 × 10⁻⁶ decrypted error limit. Projecting the decrypted input weights in plaintext showed that input encryption alone could shift the embedding by up to 3.38 × 10⁻⁶. The ciphertext projection could add up to 4.77 × 10⁻⁶ of further error relative to that plaintext calculation. These are maximum errors across channels, so they can occur at different positions and can partly cancel. [Device measurements](radeon-embedding-feedback-device.json)

Apply the [feedback patch](radeon-embedding-feedback-device.patch) after the [vocabulary patch](radeon-vocabulary-device.patch). Use the same public checkpoint head and OpenCL setup with `go -C ckks test -p 1 -v -count=1 -run '^TestRadeonEmbeddingFeedback$' .`. The inputs are test weights encrypted by the client. A selector and the next model block still need to be connected and verified.

In a matched rerun, the client encrypted each fixture at the default input scale and at 128 times that scale. The two arms shared the evaluation keys and returned embeddings at the default output scale. The higher input scale passed all three fixtures, with a worst error of 2.68 × 10⁻⁸. The default scale passed one fixture and reached 6.33 × 10⁻⁶. The updated feedback test runs both scales and reports the default-scale misses as failures. To run only the higher scale, pass `-run '^TestRadeonEmbeddingFeedback$/.+/^high-scale$'`. [Matched measurements](radeon-embedding-feedback-scales.json)

### Carry an encrypted trained activation through Radeon feedback

The client encrypted one trained final-block activation in an interleaved layout. The evaluator projected it onto eight fixed public candidate tokens and selected the winner with CKKS on the CPU. It then used the RX 5700 XT to project the encrypted selection weights through the trained tied embedding. The evaluator completed the steps without a client round trip. The client verified token 806, all 1,024 embedding channels, and a maximum embedding error of 3.41 × 10⁻⁸. [Device measurements](radeon-candidate-feedback.json)

In the single diagnostic, projection and selection on the CPU took 62.15 seconds and included four sparse refreshes. The Radeon feedback check took 17.33 seconds and included CPU comparisons against 12,582,912 modular residues. Both timings exclude key setup and client decryption. This test begins with one encrypted activation and limits selection to the eight public candidates.

Starting from the base checkout, apply the [vocabulary patch](radeon-vocabulary-device.patch), the [feedback patch](radeon-embedding-feedback-device.patch), and the [trained-activation test patch](radeon-candidate-feedback-test.patch). The last patch already includes its comparison routine. Set `RADEON_VOCABULARY_HEAD` and `RADEON_VOCABULARY_FIXTURE` to the same public checkpoint head and final-block fixture. Set `RADEON_CANDIDATE_REPORT` for JSON output and run `go -C ckks test -p 1 -v -count=1 -run '^TestRadeonFeedbackFromEncryptedScores$' .` with Radeon OpenCL enabled.

#### Reduce refreshes for a wider score margin

The medium sign composition used two CPU refreshes and returned the same token 806 from the same eight candidates. The normalized top-two margin was 0.00213. CPU projection and selection took 30.42 seconds with the medium composition and 62.15 seconds with the original four-refresh composition. The medium run's maximum embedding error was 7.21 × 10⁻⁸ across the 1,024 channels. Each arm ran once with fresh keys. The CPU timing excludes key setup, GPU feedback, and decryption. Keep the tighter profile for margins near 10⁻⁵, where the medium profile spread the encrypted weight across candidates in the matched CPU test above. [Medium composition measurements](radeon-candidate-feedback-medium.json)

Apply the [medium composition test patch](radeon-candidate-feedback-medium-test.patch) after the three patches above and rerun `TestRadeonFeedbackFromEncryptedScores` with the same fixtures.

#### Project an embedding directly from eight public candidates

The encrypted candidate mask repeats every eight slots. Eight public diagonals can map that pattern directly to the 1,024 hidden channels in one rescale. The diagnostic compared that CPU projection with the Radeon full-width embedding using the same encrypted selection. The direct projection took 0.422 seconds and the full-width projection took 15.22 seconds. The latter timer excludes mask construction and the CPU residue check. The direct path retained three levels at the block scale and matched the reference embedding within 3.05 × 10⁻⁷. The full-width path matched within 3.13 × 10⁻⁸. Each path ran once. The direct path is specialized to the eight public candidates. [Direct and full-width measurements](radeon-candidate-direct-embedding.json)

Apply the [direct embedding test patch](radeon-candidate-direct-embedding-test.patch) after the medium composition patch. Run `TestRadeonDirectEmbeddingFromEncryptedScores` with the same fixtures and OpenCL setup. `TestCandidateEmbeddingSlotLayout` exercises the slot layout with a synthetic mask on the CPU.

A separate run started from the native 1,024-slot hidden layout. It selected token 806, but the projected scores exceeded the 2 × 10⁻⁶ error gate. The worst score error was 2.44 × 10⁻⁶. Reproduce the negative result with the [native input patch](radeon-candidate-native-input-test.patch) after the medium composition patch. [Native layout measurements](radeon-candidate-native-input.json)

#### Use one rescale for the Radeon embedding

The full-width Radeon embedding accepted the same trained selection with one remaining CKKS level. Encoding the public weights for the output scale let the projection return all 1,024 hidden channels at level zero and scale 2³⁵. The maximum embedding error was 8.22 × 10⁻⁷, with relative RMS error of 1.92 × 10⁻⁵ against a 2 × 10⁻⁵ gate. In the same run the two-level projection's relative RMS error was 5.47 × 10⁻⁷. The one-level path checked 8,388,608 modular residues against the CPU reference. Each configuration ran once. [One-rescale measurements](radeon-feedback-one-rescale.json)

#### Check the one-rescale projection at the lifted mask scale

The RX 5700 XT received a known encrypted one-hot for token 50,276 at scale 2⁵¹, the scale expected after the lifted mask product. The factored evaluator produced all 1,024 channels at level zero and scale 2³⁵. The maximum absolute embedding error was 1.05 × 10⁻⁶, and the relative RMS error was 1.59 × 10⁻⁵. The OpenCL projection matched all 8,388,608 modular residues against the CPU reference. This single run starts at the embedding input. [Measurements](radeon-factored-feedback-lifted-scale.json)

Prepare the [factored evaluator with mapped key components](radeon-modup.md#map-both-components-of-the-expanded-keys) and the [trained client head](#repeat-the-plaintext-check). Apply the [lifted-scale feedback patch](radeon-factored-feedback-lifted-scale-test.patch) to that evaluator. Use the same OpenCL setup and patched Lattigo module file as the factored evaluator.

```bash
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=6GiB \
	RADEON_VOCABULARY_HEAD="$reference/client-head.bin" \
	RADEON_FEEDBACK_PORT_REPORT="$PWD/radeon-factored-feedback-lifted-scale.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 -timeout 6m \
	-modfile "$build/trained.mod" -run '^TestRadeonFactoredOneRescaleEmbedding$/^second-lane-winner$/^high-scale$' .
```

Apply the [one-rescale test patch](radeon-feedback-one-rescale-test.patch) after the medium composition patch and run `TestRadeonOneRescaleEmbeddingFeedback` with the same fixtures.

### Prepare the recurrent reference

The plaintext reference runs trained block 0 on prefix token 510 and then on feedback token 806. The first position matches all 6,144 archived values. Clearing the state before token 806 changes the scan by up to 0.06834 and the output by up to 0.01323. Both changes exceed the tolerances of the encrypted block check. [Reference digest and normalization ranges](radeon-feedback-block-reference.json)

Use the weights-only block 0 and the tied head from the [adapted export](radeon-5700xt.md#measure-the-full-12-block-adaptation). Generate an RCB1 fixture with the [reference exporter](export-radeon-feedback-block.py).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=pretrained \
	python results/export-radeon-feedback-block.py \
	--weights "$adapted/model/pbd430a-block.bin" \
	--head "$adapted/reference/client-head.bin" --out "$run/feedback-first-block.bin"
```

For the full-vocabulary fixture, add `--tokens 510 7773 369 247`. The first three IDs are the prefix for the archived hidden state. Token 247 is its expected greedy continuation. The four-position reference records the trained block output and recurrent scan after every token. Resetting the state before token 247 changes the scan by up to 0.151 and the output by up to 0.0407 in the plaintext control. [Full-vocabulary recurrent reference](radeon-full-selector-recurrent-reference.json)

### Feed the encrypted embedding into the trained recurrent block

The test selected token 806 from the same eight public candidates and used its encrypted embedding as the second input to trained block 0. The block consumed the encrypted state produced by prefix token 510. Both recurrent steps completed before test decryption. The test held the client and evaluator in one process. It checked 10,240 archived activations across the two steps. The feedback step's maximum absolute errors were 1.32 × 10⁻⁵ at the block output and 8.60 × 10⁻⁷ in the recurrent scan. [Device measurements](radeon-recurrent-feedback.json)

The eight-candidate CPU projection and selection took 58.35 seconds. The Radeon embedding diagnostic took 18.43 seconds, including its CPU residue comparison. The prefix block took 101.04 seconds. The feedback block took 122.66 seconds, including 77.39 seconds for four refreshes. The feedback step includes the extra refresh that raises the level of the incoming embedding. The timings come from one public diagnostic at ring degree 65,536. [Device measurements](radeon-recurrent-feedback.json)

Apply the three patches from the [trained activation test](#carry-an-encrypted-trained-activation-through-radeon-feedback) followed by the [recurrent test patch](radeon-recurrent-feedback-test.patch). Set `RADEON_FEEDBACK_BLOCK_REFERENCE` to the exported two-position fixture and keep the same head and final-block fixture. Run `go -C ckks test -p 1 -v -count=1 -run '^TestRadeonFeedbackIntoRecurrentBlock$' .` with Radeon OpenCL enabled.

#### Connect the encrypted vocabulary to the recurrent block

The RX 5700 XT projected a freshly encrypted trained final-block activation into 50,277 scores and selected token 247. The evaluator produced a 131,390-byte reply and used the selected token's encrypted embedding after a three-token prefix in block 0. The output retained one level for the next vocabulary projection. The client verified all 20,480 recorded values across the four positions. The largest absolute errors over those positions were 2.59 × 10⁻⁶ at the block output and 3.78 × 10⁻⁶ in the recurrent scan. [Combined device measurements](radeon-projected-recurrent-feedback.json)

The 33-refresh selection took 770.57 seconds, including both mask products. The forward vocabulary projection and embedding took 14.31 and 74.74 seconds separately. The test starts from a supplied final-block activation. It evaluates the three-token prefix and feedback in block 0, with client and evaluator roles in one process.

Prepare the [mixed-context evaluator](#produce-feedback-and-a-compact-reply-from-all-encrypted-scores). Apply the [paired score patch](radeon-paired-score-handoff.patch) and the [projected recurrent test patch](radeon-projected-recurrent-feedback-test.patch). Export the [four-position recurrent reference](#prepare-the-recurrent-reference) and the same trained score fixture used for the mixed-context test. Set the trained head and final-block fixture paths before running the integrated check.

```bash
env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=6GiB \
	RADEON_VOCABULARY_HEAD="$reference/client-head.bin" \
	RADEON_VOCABULARY_FIXTURE="$reference/pbd430a-block-23.bin" \
	RADEON_SELECTOR_GAIN_FIXTURE="$run/tightest-score-fixture.bin" \
	RADEON_SELECTOR_RECURRENT_REFERENCE="$run/feedback-first-block.bin" \
	RADEON_SELECTOR_WIDE_MIXED_REPORT="$PWD/radeon-projected-recurrent-feedback.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -v -count=1 -timeout 44m \
	-modfile "$build/trained.mod" -run '^TestRadeonProjectedFullVocabulary$' .
```

### Send a compact encrypted token reply

The evaluator reduces the two selection masks to two fractional base-256 digits in one complex slot. It switches the reply from ring degree 65,536 to 4,096 using a client-provided evaluation key. The client decrypts the reply under its separate reply key and rounds the digits back to a token ID. [Lattigo ring switching](https://github.com/tuneinsight/lattigo/blob/v6.2.0/core/rlwe/evaluator_evaluationkey.go)

In two CPU tests with fresh keys, the same encrypted token reply occupied 1,048,894 bytes before the ring switch and 65,854 bytes afterward. All six fixture tokens decoded in both runs, including both sides of the byte and vocabulary-lane boundaries. The test rejected empty masks, padding selections, and the specific half-and-half mixture of tokens 255 and 256. The 2,097,248-byte reply key pays for itself in transferred bytes after three replies. This count covers the additional reply key and the reply ciphertexts. [Wire sizes and precision](radeon-token-reply.json)

The test starts from known encrypted selection masks. Selector correctness, security review of the reply parameters, and end-to-end network timing remain separate checks. Apply the [compact reply test patch](radeon-token-reply-test.patch) and run the test without OpenCL.

```bash
go -C ckks test -p 1 -v -count=1 -run '^TestCompactEncryptedTokenReply$' \
	selector_token_reply_test.go block_ciphertext.go
```

### Use one encrypted selection for the reply and the embedding

The CPU test encrypted the eight highest logits from the trained fixture with the smallest margin. Its CKKS selector chose token 247. The evaluator used the same encrypted selection to produce the compact token reply and the 1,024-channel trained embedding. Both fresh-key runs returned the expected reply. The worst embedding error was 7.07 × 10⁻¹⁰. The test starts from eight public candidate scores at ring degree 1,024. [Measured results](radeon-trained-selector-reply.json)

The selector mask used scale 2⁵⁰. Ordinary weight multiplication and rescaling kept the reply near that scale and gave an unreadable token at the last modulus. The test encodes the public digit and embedding weights at a scale chosen to return both outputs to 2⁴² in one rescale. The ordinary-scale control was rejected in both runs. [Scale and error measurements](radeon-trained-selector-reply.json)

Generate the probe row with `--probe-out` from the [paired refresh screen](#size-an-integer-gain-for-the-paired-refresh). Apply the [league test patch](radeon-encrypted-selector-league-test.patch), [compact reply test patch](radeon-token-reply-test.patch), and [trained selector test patch](radeon-trained-selector-reply-test.patch) to the base checkout. Use the same public checkpoint head as the probe and the project’s Go build environment.

```bash
RADEON_TRAINED_REPLY_PROBE="$probe" RADEON_TRAINED_REPLY_HEAD="$head" \
	go -C ckks test -p 1 -v -count=1 -run '^TestTrainedSelectorReply$' .
```

#### Produce both outputs from the one-level Radeon mask

One diagnostic used the same encrypted mask from eight trained candidate scores for two outputs. The evaluator produced a 1,024-channel embedding with the one-rescale Radeon projection. It also reduced and switched the token reply to the client's separate reply key. Both outputs were complete before test decryption. The client recovered token 806 from the 65,854-byte serialized reply, and the embedding matched the reference within 9.89 × 10⁻⁷. The corresponding unswitched ciphertext occupies 1,048,894 bytes. The client holds both secrets inside this single-process test. [Device and wire measurements](radeon-feedback-compact-reply.json)

Use the one-rescale embedding setup and apply its patch stack, the [compact reply test patch](radeon-token-reply-test.patch), the [trained selector test patch](radeon-trained-selector-reply-test.patch), and the [joint output test patch](radeon-feedback-compact-reply-test.patch). Run `TestRadeonOneRescaleFeedbackAndCompactReply` with the same fixtures.

#### Screen a larger reply ring

The switch key is formed in the larger ring using an embedding of the reply secret. For the tested key with one ciphertext prime and one auxiliary prime, the product has log₂ modulus 94.0. As a conservative screen, the pinned ordinary-RLWE table for a weight-192 secret gives limits of 89 bits at degree 4,096 and 177 bits at degree 8,192. This comparison checks the candidate modulus at the reply ring degree. The larger-ring switching key and joint exposure require independent analysis. [Pinned parameter table](https://github.com/jdumezy/rlwe-params/blob/2eb0e137e2874b03167956eeeb32d34632be41fe/tables/128bits_security.md) · [Lattigo key generation](https://github.com/tuneinsight/lattigo/blob/v6.2.0/core/rlwe/keygenerator.go#L245) · [Reply modulus screen](radeon-reply-modulus-screen.json)

The degree-8,192 reply decoded all six CPU fixture tokens and rejected the empty, padding, and mixed-boundary controls. The compact ciphertext occupied 131,390 bytes. This check encrypts known selection masks. [Wider reply measurements](radeon-reply-8192.json)

Use the [reply modulus checker](check-radeon-reply-modulus.py) with the evaluator's parameter report and the pinned parameter checkout. Apply the [wider reply test patch](radeon-reply-8192-test.patch) after the compact reply patch and run `TestWiderCompactEncryptedTokenReply`.

#### Send two encrypted score requests to a separate evaluator

The client used two public final-block activations to prepare eight candidate scores per request. It encrypted the scores and sent them through a local process pipe. The evaluator received evaluation keys, including the switch key, and produced a compact encrypted token reply and a Radeon-computed encrypted embedding for each request. The client retained both decryption keys in its own process and decrypted after the evaluator exited. The requests returned tokens 806 and 1774. Each serialized reply occupied 131,390 bytes. The maximum absolute embedding error across both 1,024-channel outputs was 1.02 × 10⁻⁶. [Split-process measurements](radeon-split-candidate-feedback.json)

The one-time key setup generated and transferred 4.11 GB of evaluation keys in 20.57 seconds. The two request round trips took 74.93 and 66.66 seconds. The test uses a trusted local launcher and a fixed public candidate set. The client prepares the shortlist scores, and the evaluator selects the token and builds the feedback without decryption.

Apply the [split test patch](radeon-split-candidate-feedback-test.patch) after the joint output test patch. Run `TestSplitSelectorFeedback` with the same trained fixtures and Radeon OpenCL settings. Set `RADEON_SPLIT_SELECTOR_REPORT` for JSON output.

#### Transfer seeded keys for the same two requests

The repeat used seeded evaluation-key transport and the medium comparison profile. It returned the same two tokens with 131,390-byte replies, and the maximum embedding error was 1.02 × 10⁻⁶. The setup payload fell from 4.11 GB to 2.02 GB. The evaluator expanded the seeded keys locally before selection. [Seeded split-process measurements](radeon-split-selector-seeded.json) · [Unseeded control](radeon-split-candidate-feedback.json)

The two round trips took 54.05 and 48.36 seconds. The earlier unseeded run used the tighter comparison profile and took 74.93 and 66.66 seconds. Each configuration ran once. The request comparison includes the change in comparison profile and the evaluator's initial setup work.

Apply the [seeded split test patch](radeon-split-selector-seeded-test.patch) after the split test patch. Run `TestSplitSelectorSeededFeedback` with the same trained fixtures. Set `RADEON_SPLIT_SELECTOR_SEEDED_REPORT` for JSON output.

### Stream compact replies from one encrypted request

The client sends a fixed reply count, evaluation key material, and encrypted prefix frames. It closes the request pipe before evaluation. The evaluator writes each compact reply before advancing with the selected token’s encrypted embedding. The reader returns the complete ciphertext batch after checking the reply count, the end of the stream, and the evaluator’s successful exit. The client then decrypts the batch.

The CPU transport test uses real CKKS ciphertexts and a separate evaluator process with a public ring-switching key. The client retains both secret keys. A synthetic arithmetic circuit accepts two encrypted inputs and produces three replies that decrypt to 9, 20, and 42. A missing reply, extra reply data, or an unsuccessful evaluator exit causes the reader to reject the whole batch. A separate pipe test checks that the first ciphertext arrives before the evaluator advances with feedback.

Apply the [encrypted generation transport patch](radeon-encrypted-generation-transport.patch) to the base checkout. It includes an adapter for the trained recurrent model. The adapter needs a full-vocabulary selection callback. The CPU test supplies the synthetic circuit.

```bash
go -C ckks test -p 1 -v -count=1 \
	-run '^Test(EncryptedGeneration(RequestBounds|AcrossProcesses|FlushesBeforeFeedback)|EncryptedReplyBatchBounds)$' .
```

#### Check full-model autonomous generation

The two-reply verifier checks the recorded checkpoint, calibration fits, public prompt, and expected replies from the [client-selection control](tuned-radeon-fused-moddown.json). It expects one encrypted client request. The evaluator trace must show the prefix through all 24 blocks, vocabulary projection and selection, the encrypted feedback position through all 24 blocks, and the next projection and selection. It also checks GPU refresh activity and zero modulus-down fallbacks in the model refresh context.

The CPU preflight checked the shorter selector's final five folds on two held-out score vectors from the public prompt. Each fold used CKKS at ring degree 1,024 with the full evaluator's residual primes and scale. The check replayed the earlier folds in floating point and substituted encrypted unit values for their mask factors. Both unperturbed cases and both cases with a 6 × 10⁻⁶ perturbation per score matched the expected group. All four completed nine refreshes and left one level in the mask for feedback. The largest mask L1 error was 2.44 × 10⁻⁸. [Held-out tail results](radeon-autonomous-short-tail-cpu.json)

A synthetic trace control passed the ordered check. Reordering feedback, duplicating the request, omitting a projection, changing a prefix position, reporting a fallback, and changing a token each failed.

In an earlier RX 5700 XT run, the evaluator accepted one encrypted request, completed 72 block evaluations, and ran both full-vocabulary selections. The trace confirmed that the refreshed ciphertext from the first selection entered block zero of the follow-up pass. The client rejected the first compact reply because one token digit fell outside its rounding interval. The batch was withheld. [Earlier trace summary](radeon-autonomous-full-rejection.json)

The instrumented RX 5700 XT run returned both reference tokens, 273 and 611, through separate client and evaluator processes. One encrypted client request supplied both prompt positions and evaluation keys. The evaluator completed 72 block evaluations and carried the first encrypted selection into the follow-up blocks. Each vocabulary selection used 11 wide and 17 sparse refreshes. The model context recorded 4,760 GPU modulus-down conversions with zero fallbacks. The client decoded both tokens with the original reply and both alternate formats after the evaluator exited. [Full-run measurements](radeon-autonomous-full-instrumented.json)

The instrumented run took 4,451.33 seconds including setup and client verification. The two selectors took 561.50 and 598.88 seconds. The client measured a top-two projected score gap of 1.12 × 10⁻⁴ for the first reply. Its selection mask placed less than 2 × 10⁻⁸ weight on the runner-up. The largest displacement after reply ring switching was 0.00282 digit units. These measurements cover one public prompt. The earlier rejection remains unattributed.

A diagnostic run encrypted a stored plaintext first-reply activation under a fresh key and ran the full 50,277-token Radeon projection and selector. The score winner, mask winner, and production compact format all selected token 273. The largest post-switch displacement was 7.54 × 10⁻⁵ digit units. Both alternate layouts also decoded token 273 at the same reply size. The diagnostic did not consume the encrypted prefill output or the rejected ciphertext. [Archived activation replay](radeon-autonomous-rounding-replay.json)

In the stored scores, token 369 trailed 273 by 1.30 × 10⁻⁴. The two tokens share the second digit and differ by 96 in the first. In a normalized mask containing only these tokens, moving more than 0.26% of the weight to token 369 takes the first digit outside token 273's rounding interval. This calculation uses the stored scores and encoding. The failed session's actual mask weights remain unknown.

Reconstruct the shorter-selector evaluator from the public patches. The reconstructed runtime files match the source queued for the device run. The split-session tests also retain the existing optional memory diagnostic.

```bash
patches="$PWD/results"
git worktree add --detach ../radeon-autonomous 8318ba673b998f28f3d8e154ea878e42e0358f07
evaluator=$(cd ../radeon-autonomous && pwd)
for patch in scale-aligned-14-prime seeded-session radeon-refresh trimmed-seeded-session \
	compact-time-branch combined-compact-session exact-time-normalization packed-channel-layout \
	ssm-parallel-branches radeon-factored-state radeon-resident-moddown-refresh \
	radeon-moddown-generation radeon-modup-refresh-test radeon-modup-session \
	radeon-residual-key-mapping radeon-mapped-key-components radeon-factored-feedback-lifted-scale-test \
	radeon-encrypted-selector-league-test radeon-token-reply-test radeon-wide-mixed-feedback-test \
	radeon-paired-score-handoff radeon-projected-recurrent-feedback-test radeon-autonomous-short-profile; do
	git -C "$evaluator" apply "$patches/$patch.patch" || exit 1
done
```

For the instrumented run, apply the [live stage diagnostic patch](radeon-autonomous-live-stages.patch) to the shorter-selector evaluator before building.

```bash
git -C "$evaluator" apply "$patches/radeon-autonomous-live-stages.patch"
```

The optional [projection lookahead patch](radeon-projection-lookahead.patch) applies after the live stage diagnostic patch. Set `RADEON_PREFETCH_PROJECTIONS=1` for the evaluator to prepare one block's public projections while the preceding block runs. Encrypted evaluation and recurrent state updates still run in block order. The CPU scheduler test covers overlap, block order and failure cleanup. The encrypted transport and stage snapshot tests also pass.

The verified full-model serial trace recorded 277.949 seconds of projection preparation. At the recorded block durations, one-block lookahead could overlap 268.346 seconds, or 6.03% of the full diagnostic request. The calculation assumes fixed preparation and evaluation times. [Modeled overlap](radeon-projection-lookahead-plan.json)

In the Radeon pilot, the same binary ran blocks 15 and 16 across two encrypted frames. The serial session finished in 276.196 seconds, including key setup. Lookahead finished in 251.500 seconds, 8.94% sooner in this pair. Time spent waiting for projection preparation fell from 54.847 to 24.210 seconds. Both arms checked 2,048 hidden values and used 136 GPU modulus-down conversions with zero fallbacks. Each arm ran once, serial first, on a host with 78.82% recent I/O pressure at setup. The pilot leaves repeatability, peak memory and full-model latency open. [Pilot measurements](radeon-projection-lookahead-device.json)

To repeat the pilot, apply the lookahead patch and use the [shared-normalization split-session test](radeon-5700xt.md#share-input-normalization-across-both-model-branches) with blocks 15 and 16 and their fits. Use the same patched Lattigo and fused Radeon settings as the full evaluator, with `RADEON_PREFETCH_PROJECTIONS=0` for the serial arm and `1` for lookahead.

Set `lattigo` to a writable copy of Lattigo v6.2.0. Generate its `modup_control.go` from the stock evaluator using the Python step in the [modulus-raise benchmark setup](radeon-modup.md#reproduce-the-modulus-raise-benchmark). Then apply the three Lattigo patches below in order. Use the same OpenCL environment as the full-generation check.

```bash
for patch in lattigo-modup-reuse lattigo-modup-timing lattigo-modup-session-counter; do
	git -C "$lattigo" apply "$patches/$patch.patch" || exit 1
done
run=$(mktemp -d)
mkdir "$run/key-mapping"
cp "$evaluator/ckks/go.mod" "$run/evaluator.mod"
cp "$evaluator/ckks/go.sum" "$run/evaluator.sum"
go mod edit -replace "github.com/tuneinsight/lattigo/v6=$lattigo" "$run/evaluator.mod"
go -C "$evaluator/ckks" build -p 2 -modfile "$run/evaluator.mod" -o "$run/radeon-ckks" .
```

Set `adapted` to the absolute path of the [wider normalization export](../README.md#export-the-wider-normalization-ranges). Start the [Radeon heartbeat](radeon-5700xt.md#reproduce-full-tuned-generation-with-radeon-key-switching). Run the two public replies through one encrypted request.

For the instrumented run, initialize the encrypted diagnostic files before launching the client.

```bash
export RADEON_TEST_AUTONOMOUS_STAGE_FILE="$run/encrypted-stages.bin"
export RADEON_TEST_AUTONOMOUS_SHADOW_FILE="$run/shadow-replies.bin"
(
	umask 077
	: > "$RADEON_TEST_AUTONOMOUS_STAGE_FILE"
	: > "$RADEON_TEST_AUTONOMOUS_SHADOW_FILE.37"
	: > "$RADEON_TEST_AUTONOMOUS_SHADOW_FILE.48"
)
```

```bash
set -o pipefail
oracle="$patches/tuned-radeon-factored-wider-prefill.json"
fits="$adapted/fits.json"
blocks=(-model "$adapted/model/pbd430a-block.bin")
for i in $(seq -w 1 23); do blocks+=(-model "$adapted/model/pbd430a-block-$i.bin"); done
jq -c '.prompt_token_ids' "$oracle" | \
	env RUSTICL_ENABLE=radeonsi GOMAXPROCS=2 GOMEMLIMIT=11GiB \
	RADEON_GPU_REFRESH=1 RADEON_GPU_MODDOWN=fused RADEON_MODUP_MODE=combined \
	RADEON_MAPPED_KEY_COMPONENTS=all RADEON_BOOTSTRAP_KEY_DIR="$run/key-mapping" \
	RADEON_RESIDUAL_KEY_DIR="$run/key-mapping" RADEON_TEST_FACTORED_BOOTSTRAP=1 \
	RADEON_COMPACT_TIME_BRANCH=1 RADEON_VARIANCE_BIAS_FITS="$fits" RADEON_TRACE_ENCRYPTED_FEEDBACK=1 \
	"$run/radeon-ckks" -autonomous -block-log-n 16 -gpu 'RX 5700 XT' \
	-head "$adapted/reference/client-head.bin" -generate 2 "${blocks[@]}" \
	> "$run/client-replies.jsonl" 2> "$run/evaluator.log"
```

For a trace with ciphertext fingerprints, pass `--require-feedback`. The verifier checks that the selected embedding reaches the refresh and that the refreshed ciphertext reaches block zero. The CPU control used real CKKS ciphertexts with a substitute model. The verifier rejected substituted inputs, missing records, and a skipped refresh.

#### Reuse evaluation keys across autonomous prompts

Apply the [session patch](radeon-autonomous-session-reuse.patch) after the lookahead patch. With `-autonomous -autonomous-session`, send one JSON token array per line and receive one `token_ids` array per prompt. Unset both single-batch diagnostics above. Use public inputs.

The evaluator enrolls keys once and clears recurrent state for each prompt. The CPU test used real CKKS and a synthetic recurrence. Three prompts returned the expected tokens. Removing the reset changed later replies. See the [trained Radeon session](radeon-autonomous-session-reuse.md).

```bash
git -C "$evaluator" apply "$patches/radeon-autonomous-session-reuse.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$run/evaluator.mod" \
	-run '^(TestAutonomousSession(AcrossProcesses|Boundaries)|TestEncryptedGeneration(AcrossProcesses|RequestBounds))$' .
```

A later two-position request used 29,361,192 bytes. [Measured request sizes](radeon-autonomous-session-reuse-device.json)

#### Check a two-slot compact reply over a process pipe

A CPU check sent encrypted synthetic masks and evaluation keys to a separate process. The evaluator packed each reply and switched it to the client reply key. Both reply layouts sent 131,390 bytes per ciphertext. The client accepted the lightly contaminated token 273 with the two-slot format. The original format rejected that input. The two-slot format also rejected a 50/50 mixture of tokens 0 and 2, which the original format decoded as token 1. Both readers rejected a wrong layout, a truncated batch, and trailing data. The test also rejected a complete batch when the evaluator exit check failed. [Process test results](radeon-compact-reply-wire.json)

The two-slot format encodes three radix-37 digits and a weighted squared norm. The client checks the squared distance to the rounded token. This control uses synthetic masks and preconfigured reply formats. A separate signed-mask control passed that check with zero weight on the decoded token. The check provides a concentration bound only for normalized, nonnegative masks.

#### Sum both reply slots with one rotation tree

The interleaved layout assigns the two reply values to even and odd slots. It rotates the complementary terms once, adds them, and reduces both values together with even rotations. The original two-slot layout reduces each value independently. Both use the same compact ciphertext size and produce two complex reply slots.

Four CPU trials used fresh keys and synthetic masks at ring degree 2,048. The interleaved layout used 10 rotations, compared with two 10-rotation reductions in the separate layout. The decoded values agreed within 3.85 × 10⁻⁸ and all frames occupied 16,702 bytes. For a mask with 99.7% weight on token 273 and 0.3% on token 369, radix 48 recovered token 273. The production digits and radix 37 rejected that mask. Both distance checks rejected the equal mixture of tokens 0 and 2. This test covers the encoding geometry on constructed masks at reduced degree. [CPU measurements](radeon-interleaved-reply.json)

Apply the [interleaved reply test patch](radeon-interleaved-reply-test.patch) to the same evaluator source used for the autonomous generation check. With its existing OpenCL build environment, run the CPU test below. Set `RADEON_FULL_REPLY_RING=1` to exercise the larger ring profile.

```bash
git -C "$evaluator" apply "$patches/radeon-interleaved-reply-test.patch"
env GOMAXPROCS=1 go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=4 -v \
	-modfile "$modfile" -run '^TestInterleavedCompactReply$' .
```

#### Encode token bits in eight compact reply slots

The candidate places the token's 16 bits in the real and imaginary parts of eight slots. Each bit is represented by −1 or +1. The client accepts bit magnitudes between 0.5 and 1.001 and uses their signs to read the token. If at least 80% of a normalized, nonnegative mask is on one token, every signed bit has the correct sign and magnitude at least 0.6 before ciphertext error. This bound applies across vocabulary lanes and does not depend on the token indices.

A CPU check used the full 50,277-token vocabulary layout at ring degree 65,536. It switched each reply to degree 8,192, serialized it, and decoded it under the separate reply key. Both fresh-key runs at reply scale 2⁴⁰ produced the expected acceptance and token outcome for every case. The 13 cases include 20% runner-up mixtures, ambiguous selections, an empty mask, and padding. Maximum complex slot error was 7.16 × 10⁻⁷ across both runs. The 2³⁵ control missed the 2 × 10⁻⁶ numeric tolerance in all 13 cases. [Full-ring CPU measurements](radeon-signed-bit-reply.json)

The eight-slot layout keeps the 131,390-byte ciphertext and uses the existing level-zero rotation and ring-switch key shapes. It needs 19 level-zero rotations, compared with 15 for the original one-slot reply. This check covers the compact encoding on constructed masks.

Apply the signed-bit test patch after the interleaved reply test patch. Use the same evaluator, OpenCL build environment, and module file. [Signed-bit test patch](radeon-signed-bit-reply-test.patch)

```bash
git -C "$evaluator" apply "$patches/radeon-signed-bit-reply-test.patch"
env RADEON_FULL_REPLY_RING=1 GOMAXPROCS=1 go -C "$evaluator/ckks" \
	test -p 1 -parallel 1 -count=1 -v -modfile "$modfile" -run '^TestSignedBitReply$' .
```

#### Request signed-bit replies from a separate evaluator

The [session patch](radeon-signed-bit-session.patch) adds `-signed-bit-reply` to the autonomous generation client. The client requests format `RCB1` and expects eight complex slots at scale 2⁴⁰. The evaluator selects the reply encoder from the request header. The original reply layout uses `RCG1`. The [seeded switching-key experiment](#seed-the-bootstrap-switching-keys) uses `RCG2`. Both patched readers rejected the other experiment's header before parsing evaluation keys.

The CPU subprocess test used the production ring degrees. The client sent evaluation keys and encrypted masks and retained its decryption key. The evaluator sent four 131,390-byte ciphertexts. The client decoded the three valid replies and rejected the ambiguous final reply atomically. It also rejected incorrect layout and scale, truncation, trailing data, and an unsuccessful evaluator exit. The test starts from constructed masks. Full-model Radeon generation with `RCB1` awaits verification. [Transport measurements](radeon-signed-bit-session.json)

The signed-bit acceptance range checks each coordinate individually. A normalized mask distributed across several tokens can pass that check and decode a token absent from the mask. For example, equal weights on tokens 1, 2, 4, 8, and 16 decode as token 0. Keep the existing selector precision checks when evaluating this format.

Apply the session patch to the evaluator from the autonomous generation check. With the patched client and evaluator, add `-signed-bit-reply` to the client's `-autonomous -generate` command. To reproduce the CPU subprocess and argument checks, run the following command in that evaluator checkout.

```bash
git -C "$evaluator" apply "$patches/radeon-signed-bit-session.patch"
env GOMAXPROCS=1 go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$modfile" -run '^TestSignedBit(Reply(AcrossProcesses|CLIRequiresAutonomousGenerate)|RequestHeaderRejectsSeededBridgeTag)$' .
```

#### Check total and squared mask weight in the reply

The CPU prototype adds the total mask weight and the sum of squared weights to the signed-bit reply. The client checks that the total is within 0.005 of one and the squared sum is at least 0.56. For a normalized, nonnegative mask, the squared sum is at most the largest individual weight. This check therefore bounds concentration under that assumption.

The evaluator packs the two statistics as a complex value whose phase flips between halves of a 16-slot group. The client adds corresponding slots to recover the signed bits and subtracts them to recover the statistics. Sharing the final reduction uses 23 rotations at the production ring degree, compared with 34 when the signed bits and statistics are reduced separately. The ciphertext still occupies 131,390 bytes.

The production-ring CPU check rejected the diffuse five-token mixture, an equal pair, a padding-only mask, non-unit mass, and an empty mask. It decoded four valid cases, including the 20% runner-up mixture. It also checked two lower-scale mask products using comparison factors generated in plaintext from stressed archived scores and then encrypted. Lifting nine factors instead of sixteen left both masks at level one with L1 error below 7.05 × 10⁻⁶ and preserved both reply IDs. The full encrypted comparison circuit and recurrent feedback still await verification with this lower mask scale. [CPU measurements](radeon-signed-bit-concentration.json)

Apply the test patch after the signed-bit session patch. The first command checks constructed masks. To include a trained-factor replay, generate a factor fixture from the same score archive used by the combined-polish screen and set `RADEON_CONCENTRATION_FACTOR_FIXTURE` to its absolute path. [Test patch](radeon-signed-bit-concentration-test.patch) · [Fixture generator](prepare-radeon-concentration-factors.py)

```bash
git -C "$evaluator" apply "$patches/radeon-signed-bit-concentration-test.patch"
env GOMAXPROCS=1 go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$modfile" -run '^TestSignedBitReplyConcentration$' .

OPENBLAS_NUM_THREADS=1 python3 results/prepare-radeon-concentration-factors.py \
	"$scores_npz" "$factor_fixture" 0
env RADEON_CONCENTRATION_FACTOR_FIXTURE="$factor_fixture" GOMAXPROCS=1 \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$modfile" -run '^TestConcentrationFromTrainedFactors$' .
```

#### Verify the selector refresh counts

For the [shorter selector](#verify-the-shorter-comparisons-on-the-radeon), require its measured 11 wide and 17 sparse refreshes on every reply.

```bash
python3 results/verify-radeon-autonomous.py \
	--oracle "$oracle" --fits "$fits" \
	--trace "$run/evaluator.log" --replies "$run/client-replies.jsonl" \
	--require-feedback --selector-refreshes 11 17
```

Run the summary script after generation exits successfully. Its JSON contains the public token IDs, verified operation counts, and phase timings. Add `--wall-seconds` with the measured command duration to include startup and teardown. Block evaluation time includes its refresh time. [Summary script](summarize-radeon-autonomous.py)

```bash
python3 results/summarize-radeon-autonomous.py \
	--oracle "$oracle" --fits "$fits" \
	--trace "$run/evaluator.log" --replies "$run/client-replies.jsonl" \
	> "$run/summary.json"
```

#### Size the autonomous request

For the same two-token public prompt, the production key plans give an initial request of 6,640,234,179 bytes with server-side selection and 4,577,647,939 bytes with client-side selection. The calculation reproduces the measured client-selection request exactly. The merged refresh keys add 1,912,636,824 bytes and account for about 93% of the increase. The rotation-key trim brings the autonomous request to 6,545,860,643 bytes. [Byte budget](radeon-autonomous-wire-budget.json) · [Client-selection run](tuned-radeon-fused-moddown.json)

Apply the [size-test patch](radeon-autonomous-wire-budget-test.patch) after the [shorter autonomous profile](radeon-autonomous-short-profile.patch). The test serializes key shapes at degree 1,024 and scales their coefficient storage to degree 65,536. It checks the byte calculation against the measured request and the measured merged key mapping. Run the same command after applying the rotation-key trim to calculate the smaller request.

```bash
RADEON_AUTONOMOUS_WIRE_REPORT="$run/wire-budget.json" \
	go -C "$evaluator/ckks" test -p 1 -count=1 -v -modfile "$run/evaluator.mod" \
	-run '^TestAutonomousWireBudget$' .
```

#### Seed the bootstrap switching keys

Each refresh uses a dense-to-sparse key and a sparse-to-dense key. The candidate sends the seed for the uniform polynomial in each key and regenerates that polynomial in the evaluator. It uses the new `RCG2` request tag. The evaluator also accepts `RCG1` requests with both switching keys already expanded.

A CPU check sent both encodings of the same keys at degree 1,024. The evaluator recovered identical key coefficients and returned identical refreshed ciphertexts. It checked all 128 slots, with a maximum decrypted error below 2 × 10⁻⁵. A separate serialization check used zero coefficient buffers at degree 65,536 and counted 101,713,472 fewer bytes across the two keys. With the rotation-key trim, the two-token request is calculated at 6,444,147,171 bytes. [Key transfer and refresh results](radeon-autonomous-seeded-bridges.json)

Apply the [candidate patch](radeon-autonomous-seeded-bridges.patch) after the [shorter autonomous profile](radeon-autonomous-short-profile.patch). Use the patched Lattigo module from that profile.

```bash
RADEON_BRIDGE_MODULI="$patches/radeon-factored-moduli.json" \
RADEON_BRIDGE_REPORT="$run/seeded-bridge.json" \
RADEON_BRIDGE_WIRE_REPORT="$run/seeded-bridge-wire.json" \
	go -C "$evaluator/ckks" test -p 1 -count=1 -v -modfile "$run/evaluator.mod" \
	-run '^TestSeededBootstrap(SwitchKeys|SwitchWireSizes|RequestTags)$' .
```

## Repeat the plaintext check

Set `reference` to the final-block fixture directory from the [12-block adaptation](radeon-5700xt.md#measure-the-full-12-block-adaptation). Run with NumPy installed.

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-encrypted-vocab.py \
	--head "$reference/client-head.bin" --fixture "$reference/pbd430a-block-23.bin"
```

To check all vocabulary rows, add `--full-vocabulary`, `--expected-head-sha256`, and `--expected-fixture-sha256`. Use the export's matching head and fixture digests.

Run the [feedback replay](check-radeon-embedding-feedback.py) with the same head.

```bash
python3 results/check-radeon-embedding-feedback.py --head "$reference/client-head.bin"
```
