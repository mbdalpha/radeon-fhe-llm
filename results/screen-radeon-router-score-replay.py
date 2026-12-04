"""Replay the routed selector over saved full-vocabulary scores in float64."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.polynomial.chebyshev import chebval


GROUPS = 256
WIDTH = 256
VOCABULARY = 50277
ERROR_LIMIT = 3e-4
GAIN_HEADROOM = 0.45
MAX_GAIN = 512
HOLDOUT_SCORE_OFFSETS = (0, 6e-6, 1e-5)
HOLDOUT_GROUP_OFFSET = 5e-6
SCHEDULES = (("fixed_two_boosts", 128, 2), ("calibrated_two_boosts", None, 2),
             ("calibrated_three_boosts", None, 3))


def build_layout(order):
    vocabulary = len(order)
    layout = np.full((GROUPS, WIDTH), vocabulary, dtype=np.int32)
    for group, tokens in enumerate(np.array_split(order, GROUPS)):
        layout[group, :len(tokens)] = tokens
    np.testing.assert_array_equal(np.sort(layout[layout != vocabulary]), np.arange(vocabulary))
    return layout


def tournament(scores, boosts, polish, boost, gains):
    """Return scores' real comparison mask and the checks for every fold."""
    best = scores.copy()
    mask = np.ones_like(scores)
    selected_gains, peak_differences = [], []
    while best.shape[1] > 1:
        width = best.shape[1]
        half = width // 2
        left, right = best[:, :half], best[:, half:]
        delta = left - right
        if gains is None:
            maximum = max(float(np.max(np.abs(delta))), 1e-12)
            gain = min(MAX_GAIN, 2.0 ** np.floor(np.log2(GAIN_HEADROOM / maximum)))
        else:
            gain = gains[len(selected_gains)]
        selected_gains.append(int(gain) if gain >= 1 else float(gain))
        value = delta * gain
        peak = np.max(np.abs(value), axis=1)
        # Keep out-of-interval rows finite for diagnostics. They fail the gate below.
        count = boosts if isinstance(boosts, int) else boosts[len(selected_gains) - 1]
        for coefficients in [boost] * count + [polish] * 2:
            value = chebval(np.clip(value, -1, 1), coefficients)
            peak = np.maximum(peak, np.max(np.abs(value), axis=1))
        peak_differences.append(peak)
        weight = (1 + value) * 0.5
        mask *= np.tile(np.concatenate((weight, 1 - weight), axis=1),
                        (1, scores.shape[1] // width))
        best = right + weight * delta
    return mask, selected_gains, np.column_stack(peak_differences)


def pack(scores, layout, floor):
    padded = np.pad(scores, ((0, 0), (0, 1)), constant_values=floor)
    return padded[:, layout]


def fit(packed, boosts, polish, boost, fixed_gain):
    groups = packed.max(axis=2)
    gains = None if fixed_gain is None else [fixed_gain] * (GROUPS.bit_length() - 1)
    group_mask, group_gains, _ = tournament(groups, boosts, polish, boost, gains)
    local = np.einsum("rg,rgl->rl", group_mask, packed)
    _, local_gains, _ = tournament(local, boosts, polish, boost, gains)
    return group_gains, local_gains


def top_gap(rows):
    tail = np.partition(rows, -2, axis=1)[:, -2:]
    return tail[:, 1] - tail[:, 0]


def replay(scores, layout, floor, boost_count, coefficients, gains, group_offset=0, local_boosts=None):
    polish, boost = coefficients
    packed = pack(scores, layout, floor)
    groups = packed.max(axis=2)
    if group_offset:
        groups = lower_winner(groups, group_offset)
    group_mask, _, group_peaks = tournament(groups, boost_count, polish, boost, gains[0])
    local = np.einsum("rg,rgl->rl", group_mask, packed)
    local_mask, _, local_peaks = tournament(local, boost_count if local_boosts is None else local_boosts,
                                          polish, boost, gains[1])
    mask = group_mask[:, :, None] * local_mask[:, None, :]
    expected = scores.argmax(axis=1)
    reference_gap = top_gap(scores)
    reference = layout[None, :, :] == expected[:, None, None]
    reference_group = reference.any(axis=2)
    reference_row = packed[np.arange(len(scores)), reference_group.argmax(axis=1)]
    local_gap = top_gap(reference_row)
    group_gap = top_gap(groups)
    group_error = np.sum(np.abs(group_mask - reference_group), axis=1)
    score_error = np.max(np.abs(local - reference_row), axis=1)
    mask_error = np.sum(np.abs(mask - reference), axis=(1, 2))
    predicted = layout.reshape(-1)[mask.reshape(len(scores), -1).argmax(axis=1)]
    base = 256
    tokens = layout.astype(np.int64)
    digit_low = np.where(tokens < scores.shape[1], tokens % base, 0)
    digit_high = np.where(tokens < scores.shape[1], tokens // base + 1, 0)
    digit_values = np.column_stack((np.sum(mask * digit_low, axis=(1, 2)),
                                    np.sum(mask * digit_high, axis=(1, 2))))
    rounded = np.rint(digit_values)
    digit_error = np.max(np.abs(digit_values - rounded), axis=1)
    codec_token = rounded[:, 0] + base * (rounded[:, 1] - 1)
    rows = []
    for i, token in enumerate(expected):
        bounds = float(max(group_peaks[i].max(), local_peaks[i].max()))
        interval_ok = bounds <= 1 + 1e-12 and floor < scores[i].min()
        digits_valid = bool(digit_error[i] <= 0.25 and 0 <= codec_token[i] < scores.shape[1]
                            and (rounded[i] >= 0).all() and (rounded[i] < base).all())
        passed = (interval_ok and predicted[i] == token and mask_error[i] < ERROR_LIMIT
                  and digits_valid and codec_token[i] == token)
        rows.append({
            "row": i,
            "reference_top_two_gap": float(reference_gap[i]),
            "oracle_group_top_two_gap": float(group_gap[i]),
            "reference_local_top_two_gap": float(local_gap[i]),
            "group_mask_l1_error": float(group_error[i]),
            "local_score_max_absolute_error": float(score_error[i]),
            "local_margin_certified_by_error": bool(2 * score_error[i] < local_gap[i]),
            "vocabulary_mask_l1_error": float(mask_error[i]),
            "maximum_polynomial_magnitude": bounds,
            "within_calibrated_interval": bool(interval_ok),
            "mask_winner_matches_reference": bool(predicted[i] == token),
            "reply_matches_reference": bool(digits_valid and codec_token[i] == token),
            "passed": bool(passed),
        })
    return rows


def lower_winner(scores, offset):
    winner = scores.argmax(axis=1)
    changed = scores + offset
    changed[np.arange(len(scores)), winner] -= 2 * offset
    if not np.array_equal(changed.argmax(axis=1), winner):
        raise ValueError("the stress offset changed a reference winner")
    return changed


def write_vectors(path, scores, floor, gains):
    layout = build_layout(np.arange(scores.shape[1]))
    cases = []
    for offset in (0, HOLDOUT_SCORE_OFFSETS[-1]):
        values = lower_winner(scores, offset) if offset else scores
        packed = pack(values, layout, floor)
        groups = packed.max(axis=2)
        for i, token in enumerate(values.argmax(axis=1)):
            (group,), (slot,) = np.where(layout == token)
            cases.append({"row": i, "score_offset": offset,
                          "group_index": int(group), "group_scores": groups[i].tolist(),
                          "local_index": int(slot), "local_scores": packed[i, group].tolist()})
    artifact = {"group_gains": gains[0], "local_gains": gains[1], "cases": cases}
    path.write_text(json.dumps(artifact, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vectors", type=Path, help="optionally export the two 256-score CKKS inputs")
    args = parser.parse_args()
    refs = runpy.run_path(str(Path(__file__).with_name("screen-radeon-hierarchical-selector.py")))
    coefficients = refs["POLISH"], refs["BOOST"]
    with np.load(args.scores, allow_pickle=False) as archive:
        scores = {name: archive[name].astype(np.float64, copy=False) for name in ("calibration", "heldout")}
    for name, rows in scores.items():
        if rows.ndim != 2 or rows.shape[1] != VOCABULARY or not len(rows) or not np.isfinite(rows).all():
            raise ValueError(f"{name} needs finite full-vocabulary score rows")
    # Use one public padding value learned from the calibration range.
    floor = float(-2.0 ** np.ceil(np.log2(max(abs(scores["calibration"].min()), scores["calibration"].max()))))
    if not floor < scores["calibration"].min():
        floor *= 2
    report = {
        "scope": "Full-width float64 replay. Exact per-group maxima stand in for the learned router.",
        "score_archive_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        "vocabulary": VOCABULARY, "groups": GROUPS, "local_width": WIDTH,
        "padding_score": floor, "calibration_gain_headroom": GAIN_HEADROOM,
        "holdout_score_offsets": HOLDOUT_SCORE_OFFSETS,
        "holdout_group_score_offset": HOLDOUT_GROUP_OFFSET,
        "mask_l1_limit": ERROR_LIMIT, "row_counts": {name: len(rows) for name, rows in scores.items()},
        "layouts": {},
    }
    orders = {"token_order": np.arange(VOCABULARY),
              "fixed_permutation": np.random.default_rng(20261204).permutation(VOCABULARY)}
    for name, order in orders.items():
        layout = build_layout(order)
        calibration = pack(scores["calibration"], layout, floor)
        report["layouts"][name] = {}
        for profile, fixed_gain, boosts in SCHEDULES:
            gains = fit(calibration, boosts, *coefficients, fixed_gain)
            cases = {split: replay(rows, layout, floor, boosts, coefficients, gains)
                     for split, rows in scores.items()}
            stressed = {}
            for offset in HOLDOUT_SCORE_OFFSETS[1:]:
                values = lower_winner(scores["heldout"], offset)
                stressed[f"token_{offset:g}"] = replay(values, layout, floor, boosts, coefficients, gains)
            stressed["oracle_group"] = replay(scores["heldout"], layout, floor, boosts, coefficients,
                                               gains, group_offset=HOLDOUT_GROUP_OFFSET)
            report["layouts"][name][profile] = {
                "boosts_per_comparison": boosts, "group_gains": gains[0], "local_gains": gains[1],
                "passed_by_split": {split: sum(row["passed"] for row in rows) for split, rows in cases.items()},
                "stress_passed": {key: sum(row["passed"] for row in rows) for key, rows in stressed.items()},
                "cases": cases,
                "stressed_holdout": stressed,
            }
            if args.vectors and name == "token_order" and profile == "calibrated_two_boosts":
                write_vectors(args.vectors, scores["heldout"], floor, gains)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
