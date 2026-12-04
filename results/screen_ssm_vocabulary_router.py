"""Fit an affine vocabulary router for greedy decoding with exact local logits."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

import screen_ssm_affine_normalization as affine
import screen_ssm_parallel_branches as original
from screen_ssm_additional_folds import digest, load_affine_maps
from screen_ssm_tail_adapter import activations


GROUPS = 256
RIDGE = 0.03
SELECTOR_SCORE_DIVISOR = 64
WINDOWS = {"train": 48, "validation": 12, "test": 16}
SEEDS = {"train": 19400, "validation": 19401, "test": 19402}
TARGETS = ("maximum_logit", "teacher_winner")


@dataclass(frozen=True)
class VocabularyLayout:
    tokens: np.ndarray
    group_for_token: np.ndarray


@dataclass(frozen=True)
class GroupTargets:
    best_token: np.ndarray
    best_score: np.ndarray
    teacher_group: np.ndarray


def partition_vocabulary(head, count, geometry):
    vocabulary = len(head)
    if count < 2 or count & (count - 1) or count > vocabulary:
        raise ValueError("the number of groups must be a power of two within the vocabulary")
    if geometry:
        norm = np.maximum(np.linalg.norm(head, axis=1), 1e-12)
        directions = head / norm[:, None]
        groups = [np.arange(vocabulary)]
        while len(groups) < count:
            children = []
            for ids in groups:
                rows = directions[ids]
                anchor = rows[np.argmin(rows @ rows.mean(axis=0))]
                opposite = rows[np.argmin(rows @ anchor)]
                order = np.argsort(rows @ (anchor - opposite), kind="stable")
                children.extend(np.array_split(ids[order], 2))
            groups = children
    else:
        groups = np.array_split(np.arange(vocabulary), count)
    width = 1 << (max(map(len, groups)) - 1).bit_length()
    tokens = np.full((count, width), vocabulary, dtype=np.int32)
    membership = np.empty(vocabulary, dtype=np.int32)
    for group, ids in enumerate(groups):
        tokens[group, :len(ids)] = np.sort(ids)
        membership[ids] = group
    np.testing.assert_array_equal(np.sort(tokens[tokens < vocabulary]), np.arange(vocabulary))
    return VocabularyLayout(tokens, membership)


def collect_targets(features, head, layouts):
    teacher_tokens = []
    peaks = {name: [] for name in layouts}
    winners = {name: [] for name in layouts}
    for start in range(0, len(features), 64):
        logits = features[start:start + 64] @ head.T
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite reference logits")
        teacher_tokens.append(logits.argmax(axis=1))
        padded = np.pad(logits, ((0, 0), (0, 1)), constant_values=-np.inf)
        for name, layout in layouts.items():
            grouped = padded[:, layout.tokens]
            local = grouped.argmax(axis=2)
            winners[name].append(layout.tokens[np.arange(len(layout.tokens)), local])
            peaks[name].append(np.take_along_axis(grouped, local[..., None], axis=2)[..., 0])
    teacher = np.concatenate(teacher_tokens)
    targets = {}
    for name, layout in layouts.items():
        group = layout.group_for_token[teacher]
        best_token = np.concatenate(winners[name])
        np.testing.assert_array_equal(best_token[np.arange(len(teacher)), group], teacher)
        targets[name] = GroupTargets(best_token, np.concatenate(peaks[name]), group)
    return teacher, targets


def fit_routers(features, grouped_targets):
    x = features.astype(np.float64)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    x = (x - mean) / scale
    targets = {}
    for name, group in grouped_targets.items():
        targets[name, "maximum_logit"] = group.best_score
        count = group.best_score.shape[1]
        targets[name, "teacher_winner"] = np.eye(count, dtype=np.float64)[group.teacher_group]
    means = {key: values.mean(axis=0, dtype=np.float64) for key, values in targets.items()}
    gram = x.T @ x
    diagonal = np.diag_indices_from(gram)
    gram[diagonal] += RIDGE * max(float(np.mean(gram[diagonal])), 1.0)
    centered = np.concatenate([values - means[key] for key, values in targets.items()], axis=1)
    weights = np.linalg.solve(gram, x.T @ centered)
    boundaries = np.cumsum([values.shape[1] for values in targets.values()])[:-1]
    routers = {}
    for key, unit_weights in zip(targets, np.split(weights, boundaries, axis=1), strict=True):
        folded = unit_weights / scale[:, None]
        bias = means[key] - mean @ folded
        np.testing.assert_allclose(features @ folded + bias, x @ unit_weights + means[key],
                                   atol=1e-10, rtol=1e-10)
        routers[key] = (folded.astype(np.float32), bias.astype(np.float32))
    return routers


def measure(route_scores, group, teacher, labels):
    if not np.isfinite(route_scores).all():
        raise ValueError("nonfinite routing scores")
    ordered = np.argsort(-route_scores, axis=1, kind="stable")
    tokens = group.best_token[np.arange(len(teacher)), ordered[:, 0]]
    matches = int(np.count_nonzero(tokens == teacher))
    return {
        "positions": len(teacher),
        "teacher_matches": matches,
        "teacher_top1_agreement": matches / len(teacher),
        "routed_gold_top1": int(np.count_nonzero(tokens == labels)),
        "reference_gold_top1": int(np.count_nonzero(teacher == labels)),
        "teacher_group_recall": {
            str(k): float(np.mean(np.any(ordered[:, :k] == group.teacher_group[:, None], axis=1)))
            for k in (1, 2, 4, 8)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "train", "validation", "test", "affine-report",
                 "affine-maps", "out", "weights"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--raw-hidden", action="store_true",
                        help="fit directly on the hidden ciphertext layout, with the vocabulary gain folded into target scores")
    args = parser.parse_args()
    base = json.loads(args.affine_report.read_text())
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
        "scope": "Teacher-forced plaintext greedy routing. The chosen group uses the original head logits.",
        "feature_domain": "raw_hidden" if args.raw_hidden else "normalized_with_gain",
        "target_logit_divisor": SELECTOR_SCORE_DIVISOR if args.raw_hidden else 1,
        "checkpoint_sha256": checkpoint_hash,
        "tokenizer_sha256": tokenizer_hash,
        "affine_maps_sha256": maps_hash,
        "groups": GROUPS,
        "ridge": RIDGE,
        "context_tokens": original.CONTEXT,
        "unscored_context_tokens": original.WARMUP,
        "min_teacher_agreement": {"validation": affine.VALIDATION_MIN_AGREEMENT,
                                  "test": original.MIN_TEACHER_AGREEMENT},
        "splits": {},
        "validation_trials": [],
        "promote_to_encrypted": False,
    }
    with np.load(archive_path, allow_pickle=False) as archive:
        embedding = archive["emb.weight"].astype(np.float32, copy=False)
        head = archive["head.weight"].astype(np.float32, copy=False)
        gain = archive["g_out"].astype(np.float32, copy=False)
        # A positive RMS divisor leaves the ordering of the bias-free vocabulary
        # logits unchanged. Train the affine router in its actual input domain.
        target_head = head * (gain / SELECTOR_SCORE_DIVISOR) if args.raw_hidden else head
        layouts = {name: partition_vocabulary(head, GROUPS, geometry)
                   for name, geometry in (("token_order", False), ("head_geometry", True))}
        report["vocabulary"] = len(head)
        report["slots_per_group"] = layouts["token_order"].tokens.shape[1]

        def capture(name, selected_layouts):
            path = getattr(args, name)
            prior = base["splits"][name]
            source_hash = digest(path, prior["sha256"])
            inputs, tokens, starts = affine.disjoint_windows(path, tokenizer, WINDOWS[name],
                                                            prior["starts"], SEEDS[name])
            report["splits"][name] = {"sha256": source_hash, "starts": starts}
            print(f"Tracing {name} through the adapted teacher", file=sys.stderr, flush=True)
            states = activations(archive, config, maps, embedding[inputs])
            features = states[24]
            if not args.raw_hidden:
                features = original.normalize(features, 1) * gain
            teacher, grouped = collect_targets(features, target_head, selected_layouts)
            return features, teacher, grouped, tokens[:, original.WARMUP:].reshape(-1)

        train, _, grouped_train, _ = capture("train", layouts)
        valid, teacher, grouped_valid, labels = capture("validation", layouts)
        models = fit_routers(train, grouped_train)
        eligible = []
        for name, group in grouped_valid.items():
            prior = np.bincount(grouped_train[name].teacher_group, minlength=GROUPS)
            control = np.broadcast_to(prior, (len(valid), GROUPS))
            for target in ("training_prior", *TARGETS):
                if target == "training_prior":
                    route_scores = control
                else:
                    weights, bias = models[name, target]
                    route_scores = valid @ weights + bias
                metrics = measure(route_scores, group, teacher, labels)
                passes = metrics["teacher_top1_agreement"] >= affine.VALIDATION_MIN_AGREEMENT
                trial = {"partition": name, "target": target, **metrics, "passes_validation": passes}
                report["validation_trials"].append(trial)
                print(json.dumps(trial, allow_nan=False), flush=True)
                if target != "training_prior" and passes:
                    eligible.append(trial)
        if eligible:
            chosen = max(eligible, key=lambda row: (row["teacher_top1_agreement"], row["routed_gold_top1"]))
            name, target = chosen["partition"], chosen["target"]
            layout = layouts[name]
            test, teacher, grouped_test, labels = capture("test", {name: layout})
            weights, bias = models[name, target]
            result = measure(test @ weights + bias, grouped_test[name], teacher, labels)
            passed = result["teacher_top1_agreement"] >= original.MIN_TEACHER_AGREEMENT
            report.update(chosen_on_validation=chosen, test=result, promote_to_encrypted=passed)
            if passed:
                with args.weights.open("wb") as stream:
                    np.savez(stream, tokens=layout.tokens, weight=weights, bias=bias,
                             feature_domain=report["feature_domain"])
                report["weights_sha256"] = original.sha256(args.weights)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
