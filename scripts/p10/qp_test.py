"""Numerical and serialization checks. No project simulator or external writes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from p10.qp_bench import cpu, load_examples, measure
from p10.qp_sample import sink


def fixture(folder):
    writer = sink(folder, "short_brake", 1504)
    stats = {"eps_abs": 1.0e-6, "eps_rel": 1.0e-6, "max_iter": 4000, "status_val": 1}
    for i in range(5):
        writer.sample(
            "mpc",
            50 * i,
            np.diag([1.0, 1.0]),
            np.array([-2.0, -1.0]),
            np.eye(2),
            np.array([0.0, -np.inf]),
            np.array([0.6, np.inf]),
            np.array([0.6, 1.0]),
            stats,
            999,
        )
    out = writer.finish()
    return load_examples(folder / out["path"], "mpc")


class Test(unittest.TestCase):
    def test_box(self):
        with TemporaryDirectory() as d:
            rows = fixture(Path(d))
            self.assertEqual(len(rows), 3)
            for r in rows:
                self.assertEqual(r["A"].shape, (2, 2))
            _, ref = cpu(rows)
            self.assertTrue(all(r["acceptable"] for r in ref))
            stats = measure(rows, "cpu", 400, runs=2)
            self.assertEqual(stats["acceptable"], 3)
            rows[1]["z"] += 1.0
            self.assertEqual(measure(rows, "cpu", 400, runs=1)["acceptable"], 2)

    def test_no_data(self):
        with TemporaryDirectory() as d:
            writer = sink(Path(d), "hidden_hold", 1505)
            self.assertNotIn("path", writer.finish())
            self.assertFalse(list(Path(d).iterdir()))


if __name__ == "__main__":
    unittest.main()
