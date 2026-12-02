"""Return a folded HEAT decoder activation to a client with the public head."""

from client_greedy import HIDDEN_READOUT
import serve_greedy
from serve_scoped_probe import ScopedHandler


class HiddenHandler(ScopedHandler):
    def __init__(self, args):
        super().__init__(args)
        self.run_.rec.include_tail = False

    def manifest(self, hello):
        if hello.get("readout") != HIDDEN_READOUT:
            raise ValueError("expected a client that requests a hidden-state reply")
        return {**super().manifest(hello), "readout": HIDDEN_READOUT}


if __name__ == "__main__":
    serve_greedy.GreedyHandler = HiddenHandler
    serve_greedy.main()
