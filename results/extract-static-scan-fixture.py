"""Extract a square time projection from eight learned checkpoint channels."""
import argparse
import json
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
config = json.loads((args.checkpoint / "pbd430a_config.json").read_text())
indices = np.array([3, 73, 184, 275, 403, 599, 806, 983])
with np.load(args.checkpoint / "pbd430a_weights.npz", allow_pickle=False) as archive:
    layer = "blocks.20.tm."

    def select(name):
        values = archive[layer + name]
        return values[indices] if values.ndim == 1 else values[np.ix_(indices, indices)].ravel()

    activations = {key: select(name).astype(np.float64) for key, name in
                   (("Win", "win.weight"), ("Wout", "wout.weight"), ("Mix", "mix"), ("Decay", "a_raw"),
                    ("Gain", "c"), ("Direct", "dd"), ("P0", "p0"), ("P1", "p1"), ("P2", "p2"))}
    activations["Wout"] *= config["alpha_res"]
    activations["Decay"] = config["a_min"] + (config["a_max"] - config["a_min"]) / (
        1 + np.exp(-activations["Decay"]))
args.output.write_text(json.dumps({"Width": len(indices), **{k: v.tolist() for k, v in activations.items()}},
                                 allow_nan=False, indent=2) + "\n")
