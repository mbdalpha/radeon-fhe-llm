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

### Fit on the raw hidden state

Pass `--raw-hidden` to fit the affine router on the final block's raw output. The reference head folds the output gain into its weights and divides scores by 64 to match the encrypted selector. The positive RMS divisor leaves the reference token ordering unchanged. An affine router fit on normalized inputs also has a bias, so removing its RMS divisor can move a group below another group. The raw fit learns its own weights and bias in the input domain the evaluator already has.

The exported archive records `feature_domain=raw_hidden` when the fit passes the held-out quality gate. Use the exported weights with the raw hidden state and add the exported bias. The synthetic fit reproduced the reference winners after loading that archive. The adapted checkpoint quality check and encrypted group projection remain pending.

## Check the encrypted packing

The ciphertext test uses a complex ciphertext to pack both score halves. It expands one encrypted group mask across the score slots. A ciphertext multiplication and rotations then sum each local score across groups. The result repeats every local slot block, so the evaluator can narrow the logical slot count for the next comparison. Multiplying the expanded group mask by the local mask also reconstructs both vocabulary masks for encrypted token feedback.

Both layouts passed at ring degree 256 with 16 groups of 16 scores. Each layout used five fresh keys, four exact group masks at shard boundaries, and a group mask with 0.1% weight on another group. The test checked every slot of the packed group mask, the collapsed scores, and both expanded feedback masks. The largest score error across both layouts was below 1.0 × 10⁻⁷ in this run. The test supplies both encrypted masks. It exercises their arithmetic, so learned group choice and encrypted comparison accuracy remain separate checks. [Measured results and layout counts](radeon-router-packing.json)

The degree-65,536 layout uses 511 diagonals in one transform or 31 diagonals in each of two transforms. The first factored transform uses 4,096 logical slots and the second uses 32,768. The second transform costs an additional CKKS level. A plaintext check verified all 65,536 broadcast entries in each full-size layout. These counts give no device latency estimate.

The current full-model head emits level-zero logits. For an integrated test, first refresh the packed scores while the wide refresh context is available. The current selector already performs a wide refresh at this boundary. Measure the reused refresh, the two smaller comparisons, and the group mask and feedback operations together.

```bash
git apply results/radeon-router-packing-test.patch
go -C ckks test -p 1 -parallel 1 -count=1 -v -run '^TestVocabularyRouterPacking$' .
```

## Generate both masks and a token reply

The composed CPU check begins with two level-zero ciphertexts. One contains the router scores and the other contains paired vocabulary scores. The evaluator selects both the group and the local token, reconstructs the vocabulary mask, and encodes a reply with the decoder's radix-256 digits. The test decrypts after the reply is ready. Ring switching and the recurrent block are outside this check.

The degree-256 test used 16 groups of 16 scores. Each configuration received the same encrypted scores and keys within a fixture. The three ordinary fixtures use score gaps from 0.00008 to 0.00015. Every configuration failed the separate 0.000002 stress fixture. [Case results](radeon-routed-selector.json)

| Group-mask transform | Boost polynomials per comparison | Ordinary fixtures passed | Refreshes per token |
| --- | ---: | ---: | ---: |
| Factored at level 11 | 2 | 3 / 3 | 18 |
| Factored at level 11 | 1 | 1 / 3 | 15 |
| Factored at level 4 | 2 | 3 / 3 | 18 |
| Factored at level 4 with an extra reserved comparison level | 2 | 3 / 3 | 20 |
| Direct at level 3 | 2 | 3 / 3 | 17 |

Each configuration refreshed the packed vocabulary scores once. The direct broadcast accepted the level-3 group mask as produced and skipped a separate narrow refresh. The factored transform with extra reserve made three more group-comparison refreshes to eliminate that one mask refresh. These refresh counts apply to the synthetic 16-by-16 circuit.

Apply the [autonomous evaluator patch stack](radeon-encrypted-vocab.md#check-full-model-autonomous-generation), including the shorter selector profile. Then apply the two routing test patches.

```bash
git -C "$evaluator" apply "$patches/radeon-router-packing-test.patch"
git -C "$evaluator" apply "$patches/radeon-routed-selector-test.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$run/evaluator.mod" -run '^TestRoutedVocabularySelector$' .
```

## Replay scores from the adapted checkpoint

The archive contains six calibration rows from the trained final-block fixture and four held-out rows from the wider-normalization renewal replay. Each row has all 50,277 logits divided by 64. The float64 check uses exact group maxima as an oracle for the group scores. This lets the replay test the comparison schedule independently of the learned router.

The fixed gain of 128 passed one of four held-out rows in each of two vocabulary layouts. The other three rows exceeded the permitted polynomial interval. Fitting a power-of-two gain for each fold on the six calibration rows passed all four held-out rows in both layouts with two boost polynomials. Both layouts also passed the recorded perturbations to token scores and oracle group scores. A third boost gave no additional passes on these rows. [Full-width replay](radeon-router-score-replay.json)

The CPU test encrypted the oracle group scores and reference local scores separately in 256-slot ciphertexts. It used the full evaluator's residual primes in a degree-512 ring and the reduced-ring bootstrap settings. All 16 masks passed, including masks from rows with the winner's gap reduced by 0.00002. The largest mask L1 error was 1.45 × 10⁻⁷. Each mask used 16 refreshes from level zero. The full-degree device test uses the shorter schedule described below. [CKKS mask checks](radeon-router-score-masks.json)

Use the score archive with the digest in the replay report. Store the six archived final-block rows in `calibration` and the four wider-normalization rows in `heldout`. Both arrays use original token-ID order and the divide-by-64 scale.

```bash
python results/screen-radeon-router-score-replay.py \
	--scores "$scores" --out "$run/router-replay.json" --vectors "$run/router-vectors.json"

git -C "$evaluator" apply "$patches/radeon-router-score-test.patch"
env RADEON_ROUTER_SCORE_FIXTURE="$run/router-vectors.json" \
	RADEON_ROUTER_SCORE_REPORT="$run/router-masks.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$run/evaluator.mod" -run '^TestRoutedRealScoreMasks$' .
```

## Calculate the Radeon refresh budget

The level replay reproduces the mask level, reply level, and refresh counts of all 20 reduced-ring cases. At 256 groups of 256 scores, the factored layout with two boost polynomials per fold predicts one full-width refresh and 33 sparse refreshes. The sparse count includes one refresh to restore the group mask before broadcast. [Level replay and budget](radeon-routed-refresh-budget.json)

The earlier Radeon selector run used the same archived activation as the routed device comparison. It recorded 545.4 seconds across 11 full-width and 17 sparse refreshes. At that run's mean refresh times, one full-width refresh and 32 sparse refreshes use roughly the same refresh budget. The conservative 33-sparse schedule estimates 555.9 seconds for refresh alone. The estimate excludes score projection, polynomial work outside refresh, mask broadcast, reply, and feedback. [Measured Radeon baseline](radeon-short-comparisons-device.json)

```bash
python results/plan-radeon-routed-refreshes.py \
	--reduced results/radeon-routed-selector.json \
	--radeon results/radeon-short-comparisons-device.json \
	--out "$run/router-refresh-budget.json"
```

## Select a shorter comparison schedule

The search tries 256 patterns with one or two boost polynomials per fold. It keeps both final polishing polynomials. It selects the group schedule first, then selects the local schedule using the resulting weighted scores. The fit uses the six calibration rows with the existing gains and a stricter mask tolerance of 3 × 10⁻⁵. Both schedules are fixed before the four held-out rows are loaded.

The selected schedules passed the four held-out rows in float64, including each recorded stress variant. All 16 independent degree-512 CKKS mask checks passed with the full evaluator's residual primes. The largest mask L1 error was 9.96 × 10⁻⁸. The measured group comparisons used 14 refreshes and the local comparisons used 13. Both previously used 16 from level zero. [Schedule and replay](radeon-router-boost-schedule.json) · [CKKS checks](radeon-router-boost-masks.json)

The full-width factored level replay predicts one wide and 28 sparse refreshes, including a refresh to restore the group mask. At the earlier Radeon reference means, that estimates 475.4 seconds in refresh time.

```bash
python results/screen-radeon-router-boost-schedule.py \
	--scores "$scores" --replay results/radeon-router-score-replay.json \
	--budget results/radeon-routed-refresh-budget.json \
	--out "$run/router-boost-schedule.json" --vectors "$run/router-boost-vectors.json"

env RADEON_ROUTER_SCORE_FIXTURE="$run/router-boost-vectors.json" \
	RADEON_ROUTER_SCORE_REPORT="$run/router-boost-masks.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$run/evaluator.mod" -run '^TestRoutedRealScoreMasks$' .
```

## Check routed feedback on Radeon

The RX 5700 XT ran both selectors on the same freshly encrypted block-23 activation and projected all 50,277 vocabulary scores. Both decoded the reference token from a 131,390-byte compact reply. The routed feedback exceeded the maximum absolute error limit of 2 × 10⁻⁶ across the 1,024 embedding values.

| Selector | Elapsed time | Wide refreshes | Sparse refreshes | Maximum feedback error | Accuracy gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Full vocabulary | 592.12 s | 11 | 17 | 8.08 × 10⁻⁷ | Pass |
| Routed | 532.09 s | 1 | 28 | 6.54 × 10⁻⁶ | Fail |

The test ran one pair in fixed order with the full selector first. The activation is zero-based calibration row 5. The timer covers score projection, selection, reply encoding, the reply ring switch, and tied-embedding feedback. The routed arm receives encrypted group maxima computed offline from the reference scores. Learned group projection cost and accuracy remain unmeasured on the device.

The routed mask's L1 error was 3.99 × 10⁻⁴. The full selector's mask L1 error was 1.90 × 10⁻⁶. Comparing the weighted embedding from the decrypted mask with the decrypted feedback would separate mask error from the feedback projection error. [Measurements](radeon-routed-selector-device.json) · [Test source](radeon-routed-selector-device-test.patch)

The test entry point is `TestRadeonProjectedRoutedSelector`. The test reads the matching trained head, block fixture, and score fixture from `RADEON_VOCABULARY_HEAD`, `RADEON_VOCABULARY_FIXTURE`, and `RADEON_SELECTOR_GAIN_FIXTURE`. Set `RADEON_ROUTED_RADEON_PROFILE` to a JSON profile with the measured gains, boosts, padding score, and the fixture digest as `score_fixture_sha256`. Set `RADEON_ROUTED_RADEON_REPORT` to the output JSON path. The test writes both arm reports before returning a failed accuracy gate.

## Reuse the enrolled rotation keys

The factored broadcast can shift its intermediate slot layout inside the first transform. This moves the second transform's diagonal rotations into the range already used by the model projections. The selected baby-step splits determine how many existing rotation keys the broadcast can reuse.

| Degree-65,536 layout | Additional rotation keys | Additional packed enrollment bytes | Planned rotations across both transforms |
| --- | ---: | ---: | ---: |
| Default factored broadcast | 9 | 46,072,096 | 20 |
| Shifted broadcast with two extra keys | 2 | 10,682,432 | 26 |
| Shifted broadcast with existing keys | 0 | 0 | 47 |

All three layouts passed the full-size plaintext layout check and three fresh-key CKKS cases at degree 256. The key budget uses the existing full-model enrollment plan and serialized key shapes. It accounts for any key that needs a higher level. Device latency and transfer time for these layouts remain unmeasured. [Rotation and enrollment results](radeon-router-rotation-keys.json)

Apply the [packed enrollment test stack](radeon-packed-key-wire.md#reproduce-the-codec-checks) and the [routing packing test patch](radeon-router-packing-test.patch).

```bash
git -C "$evaluator" apply "$patches/radeon-router-rotation-test.patch"
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$run/evaluator.mod" -run '^TestRoutedRotationKeyPlan$' .
```

## Compare group counts at full vocabulary width

Three layouts pack the same 50,277 trained logits into 65,536 positions. The factored broadcasts map both complex lanes to the correct group across every physical slot. The screen tries token-ID order and a fixed permutation. It sets gains, comparison depths, and level reserves on six calibration rows before reading four held-out rows. The comparison uses exact group maxima as the router input.

| Groups × local slots | Factored broadcast diagonals | Passing order | Modeled sparse refreshes for passing order |
| --- | ---: | --- | ---: |
| 64 × 1,024 | 30 | None |  |
| 128 × 512 | 46 | Fixed permutation | 31 |
| 256 × 256 | 62 | Both orders | 28 |

The 64-group permutation kept an accurate mask on the four ordinary holdout rows but exceeded the polynomial interval on one row. The 128-group token-ID order passed all four ordinary rows and missed a row under each of the three stress tests. All qualifying factored schedules modeled one wide refresh. The existing 256-group layout remains the device comparison candidate. The diagonal counts cover the broadcast maps, and the refresh counts come from a level replay. The comparison leaves device latency and learned routing accuracy open. [Replay cases and level budgets](radeon-routed-geometries.json)

Use the score archive from the earlier calibration replay.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
	python results/screen-radeon-routed-geometries.py \
	--scores "$scores" --out "$run/router-geometries.json"
```

## Move one group refresh earlier

Refreshing the group scores ahead of the third fold changes which later operations share the remaining CKKS levels. The degree-512 test ran both schedules on the same ciphertext for each of eight trained group-score vectors. Each earlier schedule used 13 refreshes, and each control used 14. All group masks retained at least two levels and matched the reference group. The largest mask L1 error in the earlier arm was 1.18 × 10⁻⁷. The eight independent local-mask controls also passed. [Matched ciphertext results](radeon-routed-early-group.json)

The inputs represent the archived oracle group maxima and include the token-margin stress fixtures. The comparison measures refresh counts in the group circuit. Full-ring Radeon selection, feedback, and wall time remain open.

Apply the [earlier-refresh test patch](radeon-routed-early-group.patch) after the [score test patch](radeon-router-score-test.patch). Use the same `router-boost-vectors.json` fixture from the schedule replay above.

```bash
git -C "$evaluator" apply "$patches/radeon-routed-early-group.patch"
env RADEON_ROUTER_SCORE_FIXTURE="$run/router-boost-vectors.json" \
	RADEON_ROUTER_SCORE_REPORT="$run/router-early-group.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$modfile" -run '^TestRoutedRealScoreMasks$' .
```

## Screen fixed-point signs for a scheme-switched selector

The existing full-vocabulary selector folds opposite halves in 16 waves. The first wave compares the two CKKS lanes and forces the valid token in each pair with padding. A scheme-switched candidate would evaluate the sign of a fixed-point score difference and use the encrypted bit to select a winner. OpenFHE exposes a CKKS-to-FHEW comparison that returns to CKKS. A Radeon integration still needs a compatible key and ciphertext conversion path. [OpenFHE comparison example](https://github.com/openfheorg/openfhe-development/blob/v1.6.1/src/pke/examples/scheme-switching.cpp)

The screen propagates intervals for possible winners through the complete 50,277-token tournament. Each interval includes input score error and ambiguity from rounding a difference to zero. The screen also checks that rounding cannot wrap a signed difference out of range. It fits the signed range and selects the smallest tested width on six calibration rows. The four held-out rows come from consecutive replies to one public prompt.

| Scaling with up to 6 × 10⁻⁶ input error per score | Bits selected on calibration | Calibration winners guaranteed | Held-out winners guaranteed |
|---|---:|---:|---:|
| One range for all waves | 11 | 6 of 6 | 4 of 4 |
| One range per wave | 7 | 6 of 6 | 3 of 4 |

One held-out row needs a wider signed range than the per-wave fit allows. With the uniform range and zero input error, 10 bits covered all six calibration and four held-out rows. The screen assumes ideal selection after each sign. Ciphertext switching error, encrypted mask precision, and latency require measurement. [Precision sweep](radeon-fixed-point-selector.json)

The last eight waves contain 255 valid comparisons and accounted for 14 of the 28 refreshes in the earlier full-width CKKS run. A first encrypted comparison can start at that boundary, evaluate the remaining signs, and check the returned token mask and tied-embedding feedback. [Measured CKKS refresh counts](radeon-short-comparisons-device.json)

Use the saved score archive from the replay above to repeat the screen.

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-fixed-point-selector.py "$scores"
```

### Test encrypted signs and embedding feedback on the CPU

The OpenFHE probe encrypts eight scores from the start of the final eight waves. Each input keeps the four strongest and four weakest scores from one archived tail. The three cases come from two source rows and include the closest stressed comparison. Two fresh-key sessions matched all six winners. The smallest top-two gap was 1.10 × 10⁻⁵. The returned encrypted mask selected eight values from the trained tied embedding, with a maximum error of 2.84 × 10⁻⁷ across all 48 checked values. [Ciphertext probe results](radeon-openfhe-tail.json)

The single-worker CPU timer covers the OpenFHE argmax, including the CKKS-to-FHEW and FHEW-to-CKKS conversions. The six cases took 0.911–1.158 s each. Key setup, fresh encryption, the embedding slice, and client checks have separate costs. The probe uses the library's TOY FHEW profile, CKKS ring degree 2,048, and a configured comparison modulus of 2,048. The FHEW context's nominal plaintext capacity is 4,096. The trained 256-score tier and any Radeon speed gain require separate checks. [OpenFHE switching example](https://github.com/openfheorg/openfhe-python/blob/main/examples/pke/scheme-switching.py)

Use Python 3.12 with OpenFHE 1.6.1.0.24.4 available on the module path. Set `head` to the archived client-head export. Write the tail fixture to private scratch because it contains scores and token indices from the archived rows. [OpenFHE wheel](https://pypi.org/project/openfhe/1.6.1.0.24.4/)

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-fixed-point-selector.py "$scores" \
	--tail-fixture "$run/tail-fixture.json"
OMP_NUM_THREADS=1 python3 results/bench-radeon-openfhe-tail.py "$run/tail-fixture.json" \
	--head "$head" --toy --ring-degree 2048 --cases 3
```

### Pack the complete embedding in one ciphertext

The mask returned from FHEW repeats across the CKKS slots. A baby-step giant-step projection uses those repetitions to put all 1,024 tied-embedding values into one ciphertext. For eight candidates, it takes four rotations, eight ciphertext-plaintext products, and one rescale. Argmax and feedback both finish before diagnostic decryption.

Two fresh-key CPU sessions matched all six winners across the same three scenarios. The largest error across 6,144 embedding values was 1.86 × 10⁻⁶ against the trained winning embedding and 1.35 × 10⁻¹⁰ against the embedding weighted by the decoded mask. The projection preserves the mask's accuracy closely on these inputs. The full 256-score tail, the parameter profile intended for deployment, and stable recurrent feedback on the Radeon still need validation. [Packed embedding results](radeon-openfhe-packed-embedding.json)

Run the probe twice to repeat the fresh-key checks.

```bash
for session in 0 1; do
	OMP_NUM_THREADS=1 python3 results/bench-radeon-openfhe-tail.py "$run/tail-fixture.json" \
		--head "$head" --toy --ring-degree 2048 --cases 3 --packed-embedding \
		> "$run/packed-embedding-$session.json"
done
```

### Correct small deviations from an encrypted one-hot mask

The eight-candidate CPU run with OpenFHE's standard profiles selected the expected token at a CKKS ring degree of 65,536. Its mask L1 error was 5.94 × 10⁻⁴ and its eight-value embedding check missed the 2 × 10⁻⁶ gate at 6.44 × 10⁻⁶. The runner stopped before the 256-candidate test.

The optional correction applies the cubic x²(3 − 2x) to the encrypted mask before the tied-embedding projection. Its derivative vanishes at zero and one, so small residual weights shrink quadratically. The circuit uses two extra CKKS levels and cannot recover a winner that the comparison already flipped.

Two fresh-key runs with the CPU TOY profile used the same encrypted argmax mask for both arms. Both preserved the winner and checked all 1,024 feedback values. The maximum absolute embedding errors fell from 6.10 × 10⁻⁷ and 1.17 × 10⁻⁶ to below 10⁻¹⁰ in each run. A separate constructed mask moved 2.88 × 10⁻⁴ of the winning weight to the candidate with the most different embedding of the eight. Correcting that mask reduced the maximum embedding error from 1.35 × 10⁻⁴ to 1.17 × 10⁻⁷. The constructed mask tests feedback around a correct winner. It uses the measured residual magnitude from the standard run, with an intentionally chosen error direction. [Matched masks and standard control](radeon-openfhe-mask-polish.json)

The corrected eight-score run with OpenFHE's standard profiles also passed. On the same encrypted mask, the cubic reduced L1 error from 2.16 × 10⁻³ to 4.78 × 10⁻⁶ and the largest error across the 1,024 embedding values from 3.37 × 10⁻⁴ to 4.50 × 10⁻⁷. This is one CPU case. At 256 scores, the instrumented run hit `std::bad_alloc` in `EvalSchemeSwitchingKeyGen` under the 10 GiB address-space cap. The process reached a sampled peak of 9.79 GiB of virtual memory before it aborted. Encrypted selection and embedding projection require successful setup. [Standard-profile result](radeon-openfhe-mask-polish.json)

`--ckks-to-fhew-baby-steps` lets the CPU probe choose the rotation plan for the CKKS-to-FHEW linear transform. At eight scores with the TOY profile, a two-step plan selected the expected winner and recovered all 1,024 feedback values within 9.27 × 10⁻¹¹ after mask correction. The 256-score memory effect still needs a standard-profile run. [Smoke test](radeon-openfhe-mask-polish.json) [OpenFHE rotation planning](https://github.com/openfheorg/openfhe-development/blob/v1.6.1/src/pke/lib/scheme/ckksrns/ckksrns-utils.cpp#L677-L691)

The packed embedding projection now encodes and consumes one diagonal at a time. At ring degree 2,048, the original and streamed paths returned byte-identical ciphertexts for both eight and 256 slots. The 256-slot projection retained one encoded diagonal at a time, down from 256. The check starts with an encrypted mask and ends with all 1,024 trained embedding values. The full 256-score selector and Radeon performance remain unverified. [Matched projection results](radeon-openfhe-mask-polish.json)

```bash
OMP_NUM_THREADS=1 python3 results/bench-radeon-openfhe-tail.py "$run/tail-fixture.json" \
	--head "$head" --toy --ring-degree 2048 --packed-embedding --polish-mask --phase-progress
```

To repeat the projection comparison, save the previous probe and pass it to the matched check with the same tail fixture and head.

```bash
git show a091327:results/bench-radeon-openfhe-tail.py > "$run/openfhe-control.py"
OMP_NUM_THREADS=1 python3 results/check-radeon-openfhe-feedback-stream.py \
	"$run/openfhe-control.py" "$run/tail-fixture.json" "$head"
```

### Check a single native blind rotation per sign

Lattigo can extract a coefficient and apply a sign lookup with one blind rotation. It first switches the coefficient modulus to twice the rotation ring degree. Its implementation rounds each mask coefficient and moves nonzero even residues to the next odd residue. With the Radeon profile's weight-192 secret, the conservative bound is 288.5 rotation cells per comparison. Choosing the nearest odd residue would lower that bound to 192.5 cells. [Lattigo v6.2.0 blind rotation](https://github.com/tuneinsight/lattigo/blob/v6.2.0/core/rgsw/blindrot/evaluator.go)

The closest normalized comparison in the stressed archive gives a positive phase of 5.75 cells at degree 1,024. Of 256 synthetic samples at that phase, the stock rounding rule yielded 39 negative phases and eight zero phases. Nearest-odd rounding also produced sign flips. The synthetic replay isolates coefficient rounding before lookup and does not estimate an encrypted token error rate.

The interval check allows 6 × 10⁻⁶ error per input score and assumes exact selection after each sign. With ranges fitted per wave, degree 65,536 was the smallest tested degree that certified all six calibration rows. One held-out row exceeded the calibrated lookup range. Restricting blind rotation to the final comparison had the same calibration degree and held-out range failure. Keep the higher-precision OpenFHE path for the full tail test. The native one-rotation path would need a new range or precision profile before Radeon integration. [Coefficient replay and interval results](radeon-native-sign.json)

```bash
python3 results/screen-radeon-native-sign.py "$run/tail-fixture.json" \
	> "$run/native-sign.json"
```

### Pack the last five comparison waves into one stage

The final 32 candidates fit all 1,024 pairwise differences in the existing sparse CKKS layout. A diagonal transpose supplies one operand. The other operand is the periodic input vector. After the sign polynomial, multiply comparison weights down the rows. Each result column represents one candidate and repeats across the slots. The mask can return to the existing vocabulary layout without a separate permutation. Related work uses all-pairs SIMD comparison for encrypted ranking and argmax. [Mazzone et al., preprint](https://arxiv.org/abs/2412.15126)

The 32-candidate slot test checked all 32,768 physical slots. Its transpose uses 63 plaintext diagonals and 14 rotations. The same transform takes 26 rotations if each offset is composed from the existing projection offsets. The column product takes five more rotations. These are counts from the plaintext layout. Actual key levels, ciphertext precision, and latency still need an encrypted test.

The float64 replay ran the existing polynomial prefix and projected the final vocabulary mask through all 1,024 feedback channels. Both packed product variants met the token, mask, and embedding checks on all 20 cases, including eight held-out cases. The simple product's largest feedback error was 7.35 × 10⁻¹². The serial suffix left its polynomial interval on two held-out cases. A 128-candidate packed stage also passed the replay and requires a wider refresh context. The 32-candidate stage fits the sparse context already selected by the evaluator. [Layout and complete-mask replay](radeon-packed-tail-selector.json)

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-packed-tail.py "$run/tail-fixture.json" \
	--head "$head" --polynomials results/screen-radeon-hierarchical-selector.py
OPENBLAS_NUM_THREADS=1 python3 results/replay-radeon-packed-tail.py "$scores" \
	--head "$head" --polynomials results/screen-radeon-hierarchical-selector.py --candidates 32
```

### Limit refresh error in the packed mask

The packed circuit refreshes the comparison products before the last three row multiplications. An error in a winning column can pass through those multiplications to the mask. Finish the mask with `x²(3 − 2x)`. Its derivative is zero at both zero and one, so small errors near either endpoint contribute at quadratic order.

The bound allows independent complex perturbations in every slot of the last refresh. It covers all four row partitions and carries the resulting mask error through the full vocabulary and tied embedding. With a per-slot error budget of 10⁻⁴, the cubic kept the maximum feedback error bound at 7.77 × 10⁻⁷ across all 20 replay cases. This isolates the last packed refresh. Earlier ciphertext noise and the remaining encrypted operations still need a device check. [Refresh error bounds](radeon-packed-tail-refresh-error.json)

The cubic uses one extra multiplication level. The level replay leaves the output mask at level eight and projects no extra refresh for this profile.

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-packed-tail-refresh-error.py "$scores" --head "$head"
```

### Check the packed tail with CPU ciphertexts

The CPU check ran real CKKS bootstraps at ring degree 2,048. It started with encrypted 32-candidate score rows and used the same ciphertext for each selector pair. The packed tail used three refreshes in both cases. The serial tail used nine and finished with enough levels to project the feedback. Both masks selected the reference token. The largest packed feedback error across both 1,024-channel outputs was 1.66 × 10⁻⁷. The stress cases use two archived rows and fresh keys. [CPU ciphertext results](radeon-packed-tail-ckks-cpu.json)

A separate degree-4,096 ciphertext check verified the transpose over both physical copies of the packed matrix. The largest complex slot error was 2.34 × 10⁻⁷. The bootstrapped check starts after the polynomial prefix and measures the selector tail and its encrypted embedding. Full-model Radeon latency and precision still require a device run.

Apply the [packed selector patch](radeon-packed-tail-ckks.patch) after the [shorter-selector evaluator recipe](radeon-encrypted-vocab.md#check-full-model-autonomous-generation). The test takes a private fixture that contains archived scores and tied-embedding values. Enable the experimental selector in an autonomous evaluator with `RADEON_SELECTOR_TAIL=packed`.

```bash
git -C "$evaluator" apply "$patches/radeon-packed-tail-ckks.patch"
OPENBLAS_NUM_THREADS=1 python3 results/prepare-radeon-packed-tail-ckks.py "$scores" \
	--head "$head" --destination "$run/packed-tail-fixture.json"
env RADEON_PACKED_TAIL_FIXTURE="$run/packed-tail-fixture.json" \
	RADEON_PACKED_TAIL_REPORT="$run/packed-tail-cpu.json" \
	go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=1 -v \
	-modfile "$run/evaluator.mod" -run '^TestPackedTailCiphertext$' .
```

The package test checks a larger set of cases. To test the full ring on Radeon, set `RADEON_PACKED_TAIL_GPU='RX 5700 XT'` and run `TestPackedTailRadeon` with the same fixture and the usual OpenCL environment.

### Rescale the sum in each transpose rotation group

All plaintext mask products within a rotation group have the same CKKS scale. Add them at that scale, then rescale the subtotal before the giant rotation. This reduces the transpose from 63 rescales to 8. Rescaling after the whole transpose would use just 1 rescale and would move 13 rotations to the larger modulus.

| Rescale placement | Median CPU time | Range | Rescales | Rotations at the larger modulus |
| --- | ---: | ---: | ---: | ---: |
| Per diagonal | 44.75 ms | 44.46–45.21 ms | 63 | 13 |
| Per rotation group | 35.78 ms | 35.42–36.29 ms | 8 | 13 |
| After the final sum | 36.58 ms | 36.05–45.09 ms | 1 | 26 |

The grouped placement beat the diagonal placement in all six warmed CPU rounds, with a median paired reduction of 20.3%. Each round ran all three arms on the same ciphertext at ring degree 4,096. The grouped placement matched all 2,048 physical slots within 1.49 × 10⁻⁷ of the reference. All arms used 63 plaintext products, consumed one modulus level, and returned the default scale. Timing covers the transpose and excludes setup, encryption, and decryption. Full-model Radeon timing remains open. [Round results and work counts](radeon-packed-tail-grouped-rescale.json)

The applied patch produced the same ciphertext as the measured grouped implementation in a separate warm-up check. With the patch active at degree 2,048, the packed tail passed a calibration case and a held-out case with fresh keys and three real CKKS refreshes each. The largest error across the 2,048 feedback values was 1.43 × 10⁻⁷. The complete selector and autoregressive loop remain outside these checks.

Apply the [grouped-rescale patch](radeon-packed-tail-grouped-rescale.patch) after the packed selector patch. Use the same `TestPackedTailCiphertext` and `TestPackedTailRadeon` checks on the resulting evaluator.

### Fit the packed comparison in two refreshes

The lower-depth variant multiplies the differences by 256 and adds −0.75 to the self-comparisons before comparison. The self-comparisons then contribute almost unit weight to each candidate's product. The two boost polynomials, of degrees 63 and 127, take six and seven levels after the first refresh. The second refresh leaves enough levels for a degree-7 polish, five row products, and the final cubic. The output retains level three.

The complete float64 replay passed all 20 recorded cases, including eight held-out cases with and without score stress. Its largest tied-embedding error was 1.34 × 10⁻⁸. The chosen gain put the largest amplified score difference below 0.73 in these cases. The parameter is fixed for this experiment, so these rows establish the tested range. [Replay screen and ciphertext checks](radeon-packed-tail-shallow.json)

Three reduced-ring CKKS cases with fresh keys used two real bootstraps each and retained three levels. The largest error across the 3,072 trained feedback values was 1.59 × 10⁻⁷. The production join combined the tail with ten synthetic level-five prefix factors and an encrypted lane gate. Both output masks kept one level for a public projection. The largest error after that projection was 2.29 × 10⁻⁸. The measured scope ends before full-width score evaluation and recurrent decoding.

At ring degree 65,536 on the RX 5700 XT, the two-refresh tail took a median 34.38 s, with a range of 31.56–39.03 s. The three-refresh tail took a median 53.04 s, with a range of 50.48–56.39 s. The two-refresh tail won all four timed pairs, with a median paired reduction of 32.9%. Each pair shared the same encrypted 32 scores, and the leading arm alternated after one warm-up pair. The timer covered mask construction and refreshes. The host showed 50% I/O pressure before the run. [Raw pairs and test scope](radeon-packed-tail-shallow-device.json)

The test decrypted 1,024 mask slots and 1,024 embedding channels per arm and case. Every timed arm passed. The largest embedding error was 1.05 × 10⁻⁷ across both arms. The GPU counters recorded 550 key-switch products and 850 modulus-down conversions across the warm-up and timed pairs, with zero modulus-down fallbacks. Each timed input came from a floating-point selector prefix. The test stops at embedding feedback.

Apply the [two-refresh patch](radeon-packed-tail-shallow.patch) after the grouped-rescale patch. Set `RADEON_SELECTOR_TAIL=packed-shallow` for the experimental autonomous evaluator. Set `RADEON_PACKED_TAIL_SHALLOW=1` when running `TestPackedTailCiphertext` or `TestPackedTailRadeon` to compare both packed circuits on the same ciphertexts. The device test requires two refreshes for the lower-depth arm and three for the grouped control.

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-packed-tail-shallow.py "$scores" --head "$head"
```

### Preserve the embedding on closer scores

The six additional archived positions included a stressed case with a 4.82 × 10⁻⁶ gap at the 32-candidate tail. The degree-7 comparison plus final cubic still picked the same token. The weight left on other tokens increased the full-vocabulary embedding error to 9.89 × 10⁻⁶, above the 2 × 10⁻⁶ gate. The degree-31 comparison before the row products passed all 32 replay cases across the original and additional archives. Its largest error on the additional cases was 5.25 × 10⁻⁹. [Replay results](radeon-packed-tail-precision.json)

The degree-31 polynomial replaces the three-level comparison polish and two-level final cubic with one five-level polynomial. A degree-1,024 CPU CKKS test of the polynomial alone consumed five levels and matched all 512 decrypted slots within 7.54 × 10⁻⁸. At degree 2,048, three fresh-key CPU cases completed two real bootstraps each and retained level three. The degree-31 tail passed all three trained embedding checks. The degree-7 control missed the embedding gate in the stressed held-out case. [Precision patch](radeon-packed-tail-precision.patch)

The RX 5700 XT also passed all four trained cases at ring degree 65,536. The degree-31 tail used two refreshes per case and matched all 1,024 embedding channels within 1.07 × 10⁻⁷. The three-refresh packed control missed the stressed held-out embedding gate. The test starts with 32 candidate scores from a floating-point prefix and ends at embedding feedback. [Matched Radeon results](radeon-packed-tail-precision.json)

A separate early-fold profile modeled eight wide refreshes instead of eleven. It passed 12 calibration cases. Two of eight recurrent replay cases exceeded the comparison range, and six of 12 additional cases missed the combined score or embedding gate. Keep the existing wide comparison schedule while testing the new tail.

Apply the precision patch after the two-refresh patch. Replay the original archive and additional trained block fixture with the same tied head.

```bash
OPENBLAS_NUM_THREADS=1 python3 results/screen-radeon-packed-tail-precision.py \
	"$scores" --head "$head" --additional-fixture "$fixture"
```

### Refresh folded scores before two sparse comparisons

Refresh the folded scores at widths 512 and 128 before evaluating their comparison polynomials. The existing gains, polynomials, and 32-candidate tail carry over. The full-selector level planner predicts 11 wide and nine sparse refreshes, down from 11 wide and ten sparse refreshes with the current packed tail.

Three matched CPU CKKS pairs at ring degree 256 ran eight prefix refreshes with the existing schedule and seven with the earlier schedule. The benchmark began with 128 synthetic folded scores and used encrypted fixtures for the earlier prefix factors and tail mask. Both arms checked all 256 mask values and retained one level for projection. The largest mask L1 error was 6.12 × 10⁻⁸. The packed tail and complete Radeon generation remain to be tested with this schedule. [Patch and regression test](radeon-packed-tail-early.patch) · [Measured and modeled counts](radeon-packed-tail-early.json)

Apply the patch to the [signed-bit evaluator](radeon-signed-bit-live-stages.md) and set `RADEON_SELECTOR_TAIL=packed-shallow-early`. Pass `--selector-tail packed-shallow-early` to the [checkpoint-renewal verifier](verify-radeon-autonomous-renewal.py) to check the predicted count on every reply alongside token and feedback verification.

```bash
python3 results/plan-radeon-selector-refresh.py --packed-shallow
go -C "$evaluator/ckks" test -p 1 -parallel 1 -count=3 -v -modfile "$modfile" \
	-run '^TestEarlierPackedPrefixRefresh$' .
```

### Combine the fourth fold's two polish polynomials

The bounded degree-31 fit keeps the gate near one for positive inputs above 0.65 after amplification. The fit uses the existing odd polynomial composition and a fixed interval. The selector replaces the two degree-15 polishes only at stage 4, with the lane comparison numbered 0. The proposed schedule refreshes folded scores before stages 2 and 6.

The full-vocabulary float64 replay passed all 28 cases through the 32-candidate tail and tied embedding. The cases cover 14 distinct archived score rows with and without a 6 × 10⁻⁶ perturbation per score. The earlier unconstrained fit passed four cases at the same embedding tolerance. The bounded fit's largest embedding error bound was 5.23 × 10⁻⁹. [Replay, coefficients, and level counts](radeon-packed-prefix-bounded.json)

Two paired ring-degree-512 CKKS checks ran the six folds from stages 2 through 7 on slices of trained score vectors. The bounded path used ten refreshes per case, down from eleven, and retained three levels on the folded scores. The checks cover the encrypted scores and the part of the mask that selects within the expected final group. The full-selector model predicts ten wide and ten sparse refreshes. The full-width Radeon reply and encrypted feedback check is queued. [Evaluator and test patch](radeon-packed-prefix-bounded.patch)

Apply the patch after the [resizable gadget workspace patch](radeon-modup.md#reuse-the-opencl-allocation-across-modulus-shapes). Set `RADEON_SELECTOR_TAIL=packed-shallow-bounded` on the evaluator. Pass the same profile to the [renewal verifier](verify-radeon-autonomous-renewal.py) to check refresh counts alongside token parity.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 results/screen-radeon-packed-prefix-plateau.py \
	"$scores" --head "$head" --additional-scores "$additional_scores" \
	--prefix-fixture "$run/trained-prefix.json"
RADEON_BOUNDED_PREFIX_FIXTURE="$run/trained-prefix.json" GOMAXPROCS=2 \
	go -C "$evaluator/ckks" test -p 1 -v -count=1 -modfile "$modfile" -run '^TestBoundedPackedPrefixRefresh$' .
```

### Profile each selector refresh

Apply the [selector workspace and profiling patch](radeon-selector-refresh-profile.patch) after the [earlier-refresh patch](radeon-packed-tail-early.patch). The selector releases the wide OpenCL context and its host buffers when it enters sparse refreshes. The full bootstrap evaluator restores its original transform backend at that boundary, so it can start the next reply with a fresh GPU context.

Set `RADEON_SELECTOR_REFRESH_PROFILE=1` in the evaluator environment and capture its standard error. Each record includes refresh wall time, decomposition, packing, key upload, GPU product transfer and readback, both modulus conversions, and GPU work counts. The Linux process counters cover CPU time, major faults, storage reads, and swap occupancy. Bootstrap subphase timers describe nested work. The product window includes OpenCL transfers and the kernel.

Use the reducer to reconcile the refresh counts for each completed selection. It reports an unfinished selection separately. The record writer and reducer passed a CPU check with constructed GPU counters and sampled Linux process counters. The complete evaluator build and a profiled Radeon run remain pending. [Verification scope](radeon-selector-refresh-profile.json)

```bash
python3 results/summarize-radeon-autonomous.py \
	--selector-refresh-profile --trace "$run/evaluator.log"
```

### Reuse and scope refresh rotation keys

The [middle-width planner](plan-radeon-middle-refresh.py) checks selectors with 2,048 to 16,384 active slots against the rotation keys enrolled for the current full and sparse contexts. It allows a missing DFT rotation to use two existing rotations at the required level. Each composed rotation adds an ordinary CPU key switch. The model also counts the extra Trace and repacking rotations required by a sparse context. Only the 2,048-slot context had a candidate with no increase in the modeled operation counts. Those candidates all used configured DFT factor scales below the 18-bit floor used in this screen. The floor is a constraint on the search. Encrypted precision and device latency require separate checks.

With the current transforms, a different plan scopes each rotation key to the highest level that uses it. It keeps Trace keys at full level and accounts for conjugation and sparse repacking after the last coefficient-to-slot factor. The model lowers the levels of 27 rotation keys in the shared enrollment and reduces the expanded coefficient mapping from 9.07 GB to 8.37 GB. This preserves the transform factorization and modeled work counts. The figures describe expanded evaluator storage. Encrypted equivalence and serialized enrollment savings are pending. [Plans and work counts](radeon-middle-refresh-plan.json) · [Lattigo DFT implementation](https://github.com/tuneinsight/lattigo/blob/v6.2.0/circuits/ckks/dft/dft.go)

```bash
python3 results/plan-radeon-middle-refresh.py > "$run/middle-refresh-plan.json"
```

### Arrange the packed comparisons in cyclic rows

For column `c` and row `r`, load opponent `(c+r) mod 32`. Each column still compares one candidate against all 32 scores. All self-comparisons now occupy row zero, so that row receives the public sentinel before comparison. The same row product returns the selection mask in the original slot order.

The cyclic layout uses 32 public mask products and 10 rotations. The grouped transpose uses 63 products and 26 rotations. Both consume one modulus level and use the existing projection keys.

At ring degree 4,096, the median layout time fell from 28.31 ms to 12.43 ms. The cyclic layout won all six timed pairs, with a median paired reduction of 56.6%. Both layouts matched all 2,048 decrypted slots within 1.08 × 10⁻⁸. The test reuses one synthetic ciphertext, alternates the leading layout, and uses one CPU worker. It times layout construction. [Raw pairs and scope](radeon-packed-tail-cyclic.json)

At degree 2,048, both layouts also passed the real bootstrap, mask join, and trained embedding checks on two stressed inputs. Each pair used a fresh key. The cyclic tail used two bootstraps per input, retained level three, and matched the reference embedding within 1.41 × 10⁻⁷. The tests used synthetic prefix factors. Full-model Radeon latency remains unverified.

Apply the [cyclic layout patch](radeon-packed-tail-cyclic.patch) after the [degree-31 precision patch](radeon-packed-tail-precision.patch). In the prepared evaluator, run `TestPackedTailCyclicPeers` with `GOMAXPROCS=1`, `-p 1`, and `-count=1 -v`.
