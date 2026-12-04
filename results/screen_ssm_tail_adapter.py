"""Screen a polynomial replacement for the last recurrent blocks of FHE-SSM."""

import argparse
from itertools import chain
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

import screen_ssm_affine_normalization as affine
import screen_ssm_parallel_branches as original
from distill_depth import score
from screen_ssm_additional_folds import digest, load_affine_maps


DEPTHS = (20, 22)
SQUARE_RANK = 256
RIDGE = 0.01
WINDOWS = {"train": 32, "validation": 12, "test": 16}
SEEDS = {"train": 19310, "validation": 19311, "test": 19312}


def activations(archive, config, maps, inputs):
    """Capture each exit and the adapted teacher's final hidden state."""
    outputs = {}
    rows = inputs
    for i in range(config["n_layer"]):
        tm, cm = original.block(archive, config, i)
        residual = original.time_residual(rows, tm)
        if i in maps:
            unit = original.normalize(rows, 1)
            cm = affine.channel_with_folded_bias(tm, cm, maps[i])
        else:
            unit = original.normalize(residual, 1)
        rows = residual + original.channel_output(unit, cm)
        if not np.isfinite(rows).all():
            raise ValueError(f"nonfinite activations after block {i + 1}")
        if i + 1 in (*DEPTHS, config["n_layer"]):
            outputs[i + 1] = rows[:, original.WARMUP:].reshape(-1, rows.shape[-1]).copy()
    return outputs


def ridge(x, y):
    gram = x.T @ x
    diagonal = np.diag_indices_from(gram)
    gram[diagonal] += RIDGE * np.mean(gram[diagonal])
    return np.linalg.solve(gram, x.T @ y)


def apply_adapter(rows, weights):
    output = rows @ weights["linear"] + weights["bias"]
    if "directions" in weights:
        projected = rows @ weights["directions"] + weights["direction_bias"]
        output += np.square(projected) @ weights["readout"]
    return output


def fit_adapters(rows, target):
    """Fit both degrees on the same tokens, then fold feature centering."""
    x = rows.astype(np.float64)
    y = target.astype(np.float64)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    mean = y.mean(axis=0)
    unit = (x - center) / scale
    y -= mean

    affine_fit = ridge(unit, y)
    linear = affine_fit / scale[:, None]
    linear_weights = {"linear": linear, "bias": mean - center @ linear}
    np.testing.assert_allclose(apply_adapter(x, linear_weights), unit @ affine_fit + mean, rtol=1e-10, atol=1e-10)

    error = y - unit @ affine_fit
    directions, _, _ = np.linalg.svd(unit.T @ error, full_matrices=False)
    directions = directions[:, :min(SQUARE_RANK, unit.shape[1])]
    squared = np.square(unit @ directions)
    square_mean = squared.mean(axis=0)
    centered_squares = squared - square_mean
    design = np.concatenate((unit, centered_squares), axis=1)
    coefficients = ridge(design, y)
    linear, readout = np.split(coefficients, [x.shape[1]], axis=0)
    linear = linear / scale[:, None]
    projection = directions / scale[:, None]
    quadratic_weights = {
        "linear": linear,
        "bias": mean - center @ linear - square_mean @ readout,
        "directions": projection,
        "direction_bias": -center @ projection,
        "readout": readout,
    }
    np.testing.assert_allclose(apply_adapter(x, quadratic_weights), design @ coefficients + mean, rtol=1e-10, atol=1e-10)
    return [(1, linear_weights), (2, quadratic_weights)]


def assess(rows, target, weights, head, gain, labels, teacher):
    features = apply_adapter(rows, weights)
    if not np.isfinite(features).all():
        raise ValueError("the adapter produced nonfinite activations")
    metrics = score(features * gain, head, labels, teacher)
    metrics["target_hidden_rms_error"] = float(np.sqrt(np.mean(np.square(features - target), dtype=np.float64)))
    return metrics


def teacher_choices(target, head, gain, labels):
    features = target * gain
    choices = np.concatenate([(features[start:start + 64] @ head.T).argmax(axis=1)
                              for start in range(0, len(features), 64)])
    return choices, score(features, head, labels, choices)


def report_metrics(metrics, reference, labels, perplexity_ratio, agreement):
    result = {**metrics, "teacher_top1_agreement": metrics["greedy_matches"] / len(labels)}
    result["meets_quality_gate"] = (result["teacher_top1_agreement"] >= agreement
                                   and result["perplexity"] <= reference["perplexity"] * perplexity_ratio)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "train", "validation", "test", "affine-report", "affine-maps", "out", "weights"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.affine_report.read_text())
    base_splits = base["splits"]
    config = json.loads((args.checkpoint / "pbd430a_config.json").read_text())
    if config["n_layer"] != 24 or config["nonlin"] != "poly" or not base["promote_to_encrypted"]:
        raise ValueError("the screen requires the verified adapted 24-block polynomial checkpoint")
    archive_path = args.checkpoint / "pbd430a_weights.npz"
    checkpoint_hash = digest(archive_path, base["checkpoint_sha256"])
    tokenizer_hash = digest(args.tokenizer, base["tokenizer_sha256"])
    maps_hash = digest(args.affine_maps, base["encrypted_split_session"]["adapter_sha256"])
    maps = load_affine_maps(args.affine_maps, base["test_trial"]["parallel_blocks"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    report = {
        "scope": "Plaintext quality of fixed affine and quadratic tail adapters. Encrypted accuracy and latency require separate checks.",
        "checkpoint_sha256": checkpoint_hash,
        "tokenizer_sha256": tokenizer_hash,
        "affine_maps_sha256": maps_hash,
        "context_tokens": original.CONTEXT,
        "unscored_context_tokens": original.WARMUP,
        "square_rank": SQUARE_RANK,
        "ridge": RIDGE,
        "quality_gates": {
            "validation": {"max_perplexity_ratio": affine.VALIDATION_MAX_PERPLEXITY_RATIO,
                           "min_teacher_agreement": affine.VALIDATION_MIN_AGREEMENT},
            "test": {"max_perplexity_ratio": original.MAX_PERPLEXITY_RATIO,
                     "min_teacher_agreement": original.MIN_TEACHER_AGREEMENT},
        },
        "splits": {},
        "validation_trials": [],
        "promote_to_encrypted": False,
    }

    with np.load(archive_path, allow_pickle=False) as archive:
        embedding = archive["emb.weight"].astype(np.float32, copy=False)
        head = archive["head.weight"].astype(np.float32, copy=False)
        gain = archive["g_out"].astype(np.float32, copy=False)

        def capture(name):
            path = getattr(args, name)
            source_hash = digest(path, base_splits[name]["sha256"])
            excluded = base_splits[name]["starts"] if name != "train" else []
            inputs, tokens, starts = affine.disjoint_windows(path, tokenizer, WINDOWS[name], excluded, SEEDS[name])
            report["splits"][name] = {"sha256": source_hash, "starts": starts}
            print(f"Tracing {name} through the adapted teacher", file=sys.stderr, flush=True)
            states = activations(archive, config, maps, embedding[inputs])
            return states, tokens[:, original.WARMUP:].reshape(-1)

        training, _ = capture("train")
        validation, labels = capture("validation")
        train_target = original.normalize(training[24], 1)
        target = original.normalize(validation[24], 1)
        teacher, reference = teacher_choices(target, head, gain, labels)
        report["validation_teacher"] = reference

        eligible = []
        for depth in DEPTHS:
            for degree, fitted in fit_adapters(training[depth], train_target):
                weights = {name: value.astype(np.float32) for name, value in fitted.items()}
                folded = apply_adapter(validation[depth], weights)
                exact = apply_adapter(validation[depth].astype(np.float64), fitted)
                np.testing.assert_allclose(folded, exact, rtol=2e-5, atol=2e-5)
                metrics = assess(validation[depth], target, weights, head, gain, labels, teacher)
                trial = {
                    "retained_blocks": depth,
                    "degree": degree,
                    "max_float32_export_error": float(np.max(np.abs(folded - exact))),
                    **report_metrics(metrics, reference, labels, affine.VALIDATION_MAX_PERPLEXITY_RATIO,
                                     affine.VALIDATION_MIN_AGREEMENT),
                }
                report["validation_trials"].append(trial)
                print(json.dumps(trial, allow_nan=False), flush=True)
                if trial["meets_quality_gate"]:
                    eligible.append((trial, weights))

        if eligible:
            trial, weights = min(eligible, key=lambda match: (match[0]["retained_blocks"], match[0]["degree"],
                                                               match[0]["perplexity"]))
            test, labels = capture("test")
            target = original.normalize(test[24], 1)
            teacher, reference = teacher_choices(target, head, gain, labels)
            metrics = assess(test[trial["retained_blocks"]], target, weights, head, gain, labels, teacher)
            test_metrics = report_metrics(metrics, reference, labels, original.MAX_PERPLEXITY_RATIO,
                                          original.MIN_TEACHER_AGREEMENT)
            report.update(test_teacher=reference, chosen_on_validation=trial, test=test_metrics,
                          promote_to_encrypted=test_metrics["meets_quality_gate"])
            if report["promote_to_encrypted"]:
                with args.weights.open("wb") as stream:
                    np.savez(stream, retained_blocks=trial["retained_blocks"], **weights)
                report["weights_sha256"] = original.sha256(args.weights)

    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
