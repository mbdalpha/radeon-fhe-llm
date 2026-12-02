"""Limit HEAT rotation keys to the recorded public position range."""

from perseus import _pc
from perseus.impl.driver import diff_block
import serve_compact_probe
import serve_greedy

BAND_STEPS = [31, 62, 93, 124, 155, 186, 217, 248, 496, 744]
BAND_TOP = 28


class ScopedHandler(serve_compact_probe.CompactHandler):
    def manifest(self, hello):
        runner = self.run_
        stock = runner.manifest

        def scoped_manifest():
            used = set()
            for position in range(self.capacity):
                records = runner._record(position, self.rows, self.argmax)
                for block, record in records.items():
                    _, rotations, _ = diff_block(
                        runner.ref[block], record, runner.kv_fixed.get(block, ()),
                    )
                    for name, (kind, default) in runner.ref_dyn[block].items():
                        if kind == "r":
                            used.add(rotations.pop(name, default))
                    if rotations:
                        raise ValueError(f"unplanned dynamic rotation at position {position}, block {block}")
            print(f"[scope] dynamic rotation steps: {sorted(used)}", flush=True)
            runner.dyn_rot = sorted(used)
            runner.keys = _pc.KeySource.generate(
                [], conj=True, layout="packed", low_steps=BAND_STEPS, low_band=BAND_TOP,
            )
            return stock()

        runner.manifest = scoped_manifest
        try:
            return super().manifest(hello)
        finally:
            runner.manifest = stock


if __name__ == "__main__":
    serve_greedy.GreedyHandler = ScopedHandler
    serve_greedy.main()
