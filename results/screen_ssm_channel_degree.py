"""Screen a two-level channel gate on the checkpoint's exported activations."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np


SITE_RMS_LIMIT = 0.03


def read_fixture(path, metadata):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["fixture_sha256"]:
            raise ValueError(f"{path.name} differs from its export report")
        stream.seek(0)
        tag, width, hidden, sequences, steps = struct.unpack('<4s4I', stream.read(20))
        if (tag, width, hidden, sequences) != (b'RCB1', 1024, 4096, 2) or not 3 <= steps <= 5:
            raise ValueError("unexpected trained fixture shape")
        for _ in range(2):
            count, _, _ = struct.unpack('<Idd', stream.read(20))
            stream.seek(8 * count, 1)
        stream.seek(8 * (2 * width**2 + 8 * width), 1)

        def read(shape):
            return np.fromfile(stream, dtype='<f8', count=math.prod(shape)).reshape(shape)

        wk = read((hidden, width))
        wr = read((hidden, width))
        wv = read((width, hidden))
        stream.seek(8 * width, 1)
        q, r = read((4, hidden)), read((3, hidden))
        samples = read((sequences, steps, 6, width))
        if stream.read(1):
            raise ValueError("unexpected bytes after the fixture")
    return wk, wr, wv, q, r, samples


def evaluate(x, coefficients):
    return np.polynomial.polynomial.polyval(x, coefficients, tensor=False)


def scaled_interval(k):
    minimum, maximum = k.min(axis=0), k.max(axis=0)
    return (maximum + minimum) * 0.5, (maximum - minimum) * 0.5


def bounded_fit(q, center, radius):
    # T_3 on the fitted interval carries the only cubic component.
    c, h, cubic = center, radius, q[3]
    correction = np.array([c**3 - 0.75 * h**2 * c, -3 * c**2 + 0.75 * h**2, 3 * c])
    return q[:3] + cubic * correction


def weighted_fit(polynomial, values, other_factor, center, radius):
    degree = len(polynomial) - 1
    spread = np.maximum(radius, 1e-4)
    units = (values - center) / spread
    design = other_factor[..., None] * units[..., None] ** np.arange(degree)
    residual = other_factor * polynomial[-1] * values**degree
    gram = np.einsum("nci,ncj->cij", design, design)
    diagonal = np.arange(degree)
    energy = np.trace(gram, axis1=1, axis2=2) / degree
    gram[:, diagonal, diagonal] += np.maximum(0.02 * energy[:, None], 1e-20)
    right = np.einsum("nci,nc->ci", design, residual)
    unit_coefficients = np.linalg.solve(gram, right[..., None])[..., 0].T
    scaled = unit_coefficients / spread**np.arange(degree)[:, None]
    correction = np.zeros_like(scaled)
    for order, coefficient in enumerate(scaled):
        for power in range(order + 1):
            correction[power] += coefficient * math.comb(order, power) * (-center)**(order-power)
    return polynomial[:-1] + correction


def errors(estimate, wanted):
    delta = estimate - wanted
    return {"relative_rms": float(np.linalg.norm(delta) / np.linalg.norm(wanted)),
            "max_absolute": float(np.max(np.abs(delta)))}


def refit_readout(features, reference, original):
    fit = features[0]
    gram = fit @ fit.T
    gram.flat[::len(fit)+1] += 0.1 * np.trace(gram) / len(fit)
    dual = np.linalg.solve(gram, reference[0] - original[0])
    return original + (features @ fit.T) @ dual


def screen(path):
    metadata = json.loads(path.with_suffix(".json").read_text())
    wk, wr, wv, q, r, rows = read_fixture(path, metadata)
    channel_norm = rows[:, :, 4, :]
    k = channel_norm @ wk.T
    gate_input = channel_norm @ wr.T
    activation = evaluate(k, q)
    gate = evaluate(gate_input, r)
    target = (activation * gate) @ wv.T
    control = errors(target, rows[:, :, 5, :] - rows[:, :, 3, :])
    if control["max_absolute"] > 2e-6:
        raise ValueError(f"trained reference did not reproduce on block {metadata['block_index']}: {control}")
    center, radius = scaled_interval(k[0])
    gate_center, gate_radius = scaled_interval(gate_input[0])
    bounded_linear = r[:2] + r[2] * np.stack((0.5 * gate_radius**2 - gate_center**2, 2 * gate_center))
    candidates = {
        "drop_cubic_activation": (q[:3], r),
        "interval_quadratic_activation": (bounded_fit(q, center, radius), r),
        "gate_weighted_quadratic_activation": (weighted_fit(q, k[0], gate[0], center, radius), r),
        "drop_quadratic_gate": (q, r[:2]),
        "interval_linear_gate": (q, bounded_linear),
        "activation_weighted_linear_gate": (
            q, weighted_fit(r, gate_input[0], activation[0], gate_center, gate_radius)),
    }
    variants = {}
    for arm, (activation_coefficients, gate_coefficients) in candidates.items():
        q32, r32 = (coefficients.astype(np.float32).astype(np.float64)
                    for coefficients in (activation_coefficients, gate_coefficients))
        gate_value = evaluate(gate_input, r32)
        product = evaluate(k, q32) * gate_value
        result = product @ wv.T
        refit = refit_readout(product, target, result)
        variants[arm] = {"fit": errors(result[0], target[0]), "heldout": errors(result[1], target[1]),
                         "fit_after_readout_refit": errors(refit[0], target[0]),
                         "heldout_after_readout_refit": errors(refit[1], target[1]),
                         "max_export_coefficient": float(max(np.abs(q32).max(), np.abs(r32).max()))}
        if len(r32) == 2:
            low, high = q32[0] + q32[1] * k, q32[2] + q32[3] * k
            regrouped = k**2 * (high * gate_value) + low * gate_value
            variants[arm]["degree_four_factorization_error"] = float(np.abs(regrouped - product).max())
    return {"block": metadata["block_index"], "shared_normalization": metadata["parallel_branches"],
            "checkpoint_sha256": metadata["checkpoint_sha256"], "fixture_sha256": metadata["fixture_sha256"],
            "reference_error": control, "fit_positions": len(k[0]), "heldout_positions": len(k[1]),
            "heldout_projection_values_outside_fit_interval": int(np.count_nonzero(np.abs(k[1]-center) > radius + 1e-12)),
            "variants": variants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, nargs="+")
    args = parser.parse_args()
    blocks = [screen(path) for path in args.fixture]
    if len({block["checkpoint_sha256"] for block in blocks}) != 1:
        raise ValueError("expected fixtures from a single trained checkpoint")
    candidates = [{"block": block["block"], "arm": name, "readout_refit": metric == "heldout_after_readout_refit"}
                  for block in blocks for name, result in block["variants"].items()
                  for metric in ("heldout", "heldout_after_readout_refit")
                  if result[metric]["relative_rms"] <= SITE_RMS_LIMIT]
    print(json.dumps({"scope": "Float64 channel-branch replay with float32 polynomial coefficients and "
                               "float64 readout corrections. "
                               "Fits use the first archived sequence only. No language-quality or device measurement.",
                      "heldout_channel_relative_rms_limit": SITE_RMS_LIMIT, "blocks": blocks,
                      "eligible_for_language_quality_screen": candidates}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
