"""Fit a correction that folds into the time readout of an extra shared-normalization block."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import screen_ssm_additional_folds as extra
import screen_ssm_affine_normalization as affine
import screen_ssm_parallel_branches as original


def ridge_equations(features, missing_channel):
    x = features.reshape(-1, features.shape[-1]).astype(np.float64)
    error = missing_channel.reshape(x.shape).astype(np.float64)
    gram = x.T @ x
    energy = gram.diagonal().copy()
    ridge = 0.1 * energy.mean()
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("the time readout has no finite variation for fitting")
    gram.flat[:: len(gram) + 1] += ridge
    return gram, x.T @ error


def fold_readout(time, arm, adjustment):
    weight = time["wout.weight"]
    if arm == "gate":
        updated = weight + adjustment.T
    elif arm == "diagonal":
        updated = weight * (1 + adjustment[:, None])
    else:
        updated = weight + adjustment.T @ weight
    return {**time, "wout.weight": updated.astype(weight.dtype, copy=False)}


def prefix_rows(rows, model, base_maps, block):
    for index, (tm, cm) in enumerate(model[:block]):
        residual = original.time_residual(rows, tm)
        if index in base_maps:
            unit = original.normalize(rows, 1)
            cm = affine.channel_with_folded_bias(tm, cm, base_maps[index])
        else:
            unit = original.normalize(residual, 1)
        rows = residual + original.channel_output(unit, cm)
    return rows


def fit_candidates(rows, time, channel):
    gate = original.time_gate_features(rows, time)
    delta = original.mapped(gate, time["wout.weight"].T)
    residual = rows + delta
    unit = original.normalize(rows, 1)
    target = original.normalize(residual, 1)
    mapping = affine.fit_affine(unit, target)
    exact = original.channel_output(target, channel)
    candidate = original.channel_output(unit, affine.channel_with_folded_bias(time, channel, mapping))
    error = exact - candidate
    fit = slice(0, affine.FIT_WINDOWS), slice(original.WARMUP, None)
    rank = slice(affine.FIT_WINDOWS, None), slice(original.WARMUP, None)
    time_gram, time_output = ridge_equations(delta[fit], error[fit])
    gate_gram, gate_output = ridge_equations(gate[fit], error[fit])
    options = {
        "diagonal": time_output.diagonal() / time_gram.diagonal(),
        "dense": np.linalg.solve(time_gram, time_output),
        "gate": np.linalg.solve(gate_gram, gate_output),
    }
    rank_y = error[rank].astype(np.float64)
    loss = {"affine_only": float(np.mean(rank_y**2))}
    probe = rows[-1:].astype(np.float64)
    tm = {key: value.astype(np.float64) for key, value in time.items()}
    probe_gate = original.time_gate_features(probe, tm)
    probe_delta = original.mapped(probe_gate, tm["wout.weight"].T)
    for name, correction in options.items():
        rank_features = gate if name == "gate" else delta
        rank_correction = original.mapped(rank_features[rank].astype(np.float64), correction)
        loss[name] = float(np.mean((rank_y - rank_correction)**2))
        probe_features = probe_gate if name == "gate" else probe_delta
        via_fold = original.time_residual(probe, fold_readout(tm, name, correction))
        np.testing.assert_allclose(via_fold, probe + probe_delta + original.mapped(probe_features, correction),
                                   rtol=2e-12, atol=2e-12)
    return mapping, options, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "train", "validation", "previous", "base", "base-maps", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--block", type=int, default=9)
    args = parser.parse_args()
    base = json.loads(args.base.read_text())
    previous = json.loads(args.previous.read_text())
    layout = base["test_trial"]["parallel_blocks"]
    extra.require(len(layout) == 12 and base["promote_to_encrypted"], "expected the verified 12-map model")
    extra.require(0 <= args.block < 24 and args.block not in layout, "the additional block must be serial")
    weights = args.checkpoint / "pbd430a_weights.npz"
    input_digests = {
        "checkpoint_sha256": extra.digest(weights, base["checkpoint_sha256"]),
        "tokenizer_sha256": extra.digest(args.tokenizer, base["tokenizer_sha256"]),
        "base_adapter_sha256": extra.digest(args.base_maps, base["encrypted_split_session"]["adapter_sha256"]),
    }
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prior_validation = set()
    for earlier in (previous["initial_quality_screen"], previous["extended_quality_screen"]):
        prior_validation.update(earlier["splits"]["validation"]["starts"])
    splits = {}
    for split, count, excluded, seed in (
        ("train", affine.FIT_WINDOWS + affine.RANK_WINDOWS, [], 14620),
        ("validation", affine.VALIDATION_WINDOWS, sorted(prior_validation), 14621),
    ):
        source = getattr(args, split)
        extra.digest(source, base["splits"][split]["sha256"])
        tokens, labels, starts = affine.disjoint_windows(source, tokenizer, count, excluded, seed)
        extra.require(starts == base["splits"][split]["starts"], f"{split} windows differ from the 12-map replay")
        splits[split] = tokens, labels
    config = json.loads((args.checkpoint / "pbd430a_config.json").read_text())
    extra.require(config["n_layer"] == 24 and config["nonlin"] == "poly", "expected the polynomial checkpoint")
    with np.load(weights, allow_pickle=False) as archive:
        model = [original.block(archive, config, i) for i in range(24)]
        embed, head, gain = [archive[name].astype(np.float32, copy=False)
                             for name in ("emb.weight", "head.weight", "g_out")]
    train, _ = splits["train"]
    val, labels = splits["validation"]
    maps = extra.load_affine_maps(args.base_maps, layout)
    trained = prefix_rows(embed[train], model, maps, args.block)
    print(f"Fitting time readout for block {args.block}", flush=True)
    mapping, adjustments, ranking = fit_candidates(trained, *model[args.block])
    print(json.dumps({"training_rank_channel_mse": ranking}, allow_nan=False), flush=True)

    stock, teacher = original.evaluate(embed[val], labels, model, None, set(), [], head, gain)
    control = affine.score_affine(embed[val], labels, model, maps, head, gain, teacher)
    checked = base["chosen_arm_validation_replay"]
    extra.require(control["teacher_top1_matches"] == checked["teacher_top1_matches"]
                  and abs(control["nll"] - checked["nll"]) <= 1e-6,
                  "the 12-block control did not reproduce its validation result")

    fit = {**maps, args.block: mapping}
    best = min(ranking, key=ranking.get)
    examined = {}
    for arm in dict.fromkeys(("affine_only", best)):
        modified = list(model)
        if arm in adjustments:
            tm, cm = modified[args.block]
            modified[args.block] = fold_readout(tm, arm, adjustments[arm]), cm
        validation = affine.score_affine(embed[val], labels, modified, fit, head, gain, teacher)
        examined[arm] = {
            "validation": validation,
            "meets_validation_margin": affine.passes_validation(validation, stock),
        }
        print(json.dumps({arm: examined[arm]}, allow_nan=False), flush=True)

    report = {
        **input_digests,
        "scope": "Plaintext replay. The learned time correction folds into the existing output matrix.",
        "block": args.block, "parallel_blocks": sorted(fit), "gate": base["gate"],
        "splits": {name: base["splits"][name] for name in ("train", "validation")},
        "stock_validation": stock, "twelve_block_control_validation": control,
        "training_rank_channel_mse": ranking, "rank_selected_arm": best, "arms": examined,
        "independent_test_measured": False, "encrypted_run_measured": False,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if best in adjustments and examined[best]["meets_validation_margin"]:
        np.savez(args.out.with_suffix(".npz"), mapping=mapping[0], bias=mapping[1],
                 arm=best, time_readout=adjustments[best])


if __name__ == "__main__":
    main()
