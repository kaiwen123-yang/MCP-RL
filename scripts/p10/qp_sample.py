"""Capture real DEV QPs only from a non-timed replica. No solve or controller changes."""

from pathlib import Path

import numpy as np
from p07.common import check, sha


class Capture:
    def __init__(self, path, card, parent):
        self.path = Path(path)
        self.card = card
        self.parent = int(parent)
        self.clock = {"mpc": [], "wbc": []}
        self.data = {}

    def sample(self, kind, tick, P, q, A, lo, hi, z, stats, elapsed_ns):
        if kind not in self.clock:
            return
        before = self.clock[kind]
        if len(before) >= 3 or (before and tick - before[-1] < 50):
            return
        if stats.get("status_val") not in (1, 2):
            return
        from scipy import sparse

        prefix = kind + str(len(before)) + "_"
        for key, arr in [("P", P), ("A", A)]:
            mat = sparse.csc_matrix(arr, copy=True)
            for field, vec in [
                ("shape", mat.shape),
                ("data", mat.data),
                ("cols", mat.indptr),
                ("rows", mat.indices),
            ]:
                self.data[prefix + key + "_" + field] = np.array(vec, copy=True)
        for key, vec in [
            ("q", q),
            ("lo", lo),
            ("hi", hi),
            ("z", z),
            ("tick", tick),
            ("elapsed_ns", elapsed_ns),
        ]:
            self.data[prefix + key] = np.array(vec, dtype=np.float64, copy=True)
        self.data[prefix + "settings"] = np.array(
            [stats["eps_abs"], stats["eps_rel"], stats["max_iter"]], float
        )
        before.append(int(tick))

    def finish(self):
        rec = {"card": self.card, "parent": self.parent, "ticks": self.clock}
        if self.data:
            dest = self.path / "qp_sample.npz"
            check(not dest.exists(), "sample already exists")
            np.savez_compressed(dest, **self.data)
            rec.update(path=dest.name, sha256=sha(dest))
        return rec


def sink(path, card, parent):
    return Capture(path, card, parent)
