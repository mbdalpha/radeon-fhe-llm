"""Fit the folded affine map to the original channel residual output."""

import numpy as np

from export_block import channel_mix


def channel_loss(normalized, expected, cm, gradient=False):
    features = normalized * cm["g2"]
    if not gradient:
        difference = channel_mix(features, cm) - expected
        return float(np.mean(np.square(difference, dtype=np.float64)))

    k = features @ cm["wk.weight"].T
    r = features @ cm["wr.weight"].T
    act = cm["q0"] + k * (cm["q1"] + k * (cm["q2"] + k * cm["q3"]))
    gate = cm["r0"] + r * (cm["r1"] + r * cm["r2"])
    difference = (act * gate) @ cm["wv.weight"].T - expected
    loss = float(np.mean(np.square(difference, dtype=np.float64)))
    upstream = (difference @ cm["wv.weight"]) * (2 / difference.size)
    dk = upstream * gate * (cm["q1"] + k * (2 * cm["q2"] + 3 * k * cm["q3"]))
    dr = upstream * act * (cm["r1"] + 2 * r * cm["r2"])
    return loss, (dk @ cm["wk.weight"] + dr @ cm["wr.weight"]) * cm["g2"]


def augmented(features):
    flat = features.reshape(-1, features.shape[-1])
    out = np.empty((len(flat), flat.shape[-1] + 1), dtype=flat.dtype)
    out[:, :-1], out[:, -1] = flat, 1
    return out


def refine(unit, target, cm, initial, fit_windows, warmup, steps=4):
    train = augmented(unit[:fit_windows, warmup:])
    rank = augmented(unit[fit_windows:, warmup:])
    expected_train, expected_rank = (
        channel_mix(rows.reshape(-1, rows.shape[-1]) * cm["g2"], cm)
        for rows in (target[:fit_windows, warmup:], target[fit_windows:, warmup:])
    )
    weights = np.vstack(initial).astype(train.dtype)
    gram = (train.T @ train) / len(train)
    diagonal = np.diag_indices_from(gram)
    gram[diagonal] += 0.1 * np.mean(gram[diagonal])
    preconditioner = np.linalg.solve(gram.astype(np.float64), np.eye(gram.shape[0])).astype(train.dtype)
    initial_train_loss = channel_loss(train @ weights, expected_train, cm)
    initial_rank_loss = channel_loss(rank @ weights, expected_rank, cm)
    best_rank_loss = initial_rank_loss
    best_weights = weights
    accepted_steps = 0
    for _ in range(steps):
        baseline, local_gradient = channel_loss(train @ weights, expected_train, cm, gradient=True)
        direction = preconditioner @ (train.T @ local_gradient)
        predicted_change = float(np.sqrt(np.mean(np.square(train @ direction, dtype=np.float64))))
        if not np.isfinite(predicted_change) or predicted_change == 0:
            break
        direction *= 0.02 / predicted_change
        for scale in (1, 0.5, 0.25, 0.125):
            candidate = weights - scale * direction
            loss = channel_loss(train @ candidate, expected_train, cm)
            if np.isfinite(loss) and loss < baseline:
                weights = candidate
                accepted_steps += 1
                rank_loss = channel_loss(rank @ weights, expected_rank, cm)
                if rank_loss < best_rank_loss:
                    best_rank_loss = rank_loss
                    best_weights = weights
                break
        else:
            break
    metrics = {
        "accepted_train_steps": accepted_steps,
        "training_mse_before": initial_train_loss,
        "training_mse_after": channel_loss(train @ best_weights, expected_train, cm),
        "ranking_mse_before": initial_rank_loss,
        "ranking_mse_after": best_rank_loss,
    }
    return (best_weights[:-1].astype(np.float64), best_weights[-1].astype(np.float64)), metrics
