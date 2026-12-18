"""Causal fixtures for R, no real physics jobs."""

import io
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from p09 import learn_data as ld
from p12 import n
from . import pulse, refresh as v, r


def make():
    rng = np.random.default_rng(187)
    x = rng.normal(size=(8, 2, 217))
    z = rng.normal(size=(8, 2, 2, 217))
    rows = []
    for i in range(8):
        for s in range(2):
            for j in range(2):
                y = ld._empty(i, ld.CARDS[j])
                y.update(
                    valid=True,
                    mature=True,
                    history=True,
                    x=ld.features(x[i, j]),
                    later=ld.features(z[i, s, j]),
                    score=rng.normal(1, 0.015, 9),
                    risk=np.zeros(9),
                    success=np.ones(9, bool),
                    multi=rng.normal(0.4, 0.05, (9, 3)),
                )
                y["score"][3 + s] = 1.15
                rows.append(y)
    return ld.Table(rows, 0.0), x, z


class Test(unittest.TestCase):
    def test_six(self):
        torch.set_num_threads(1)
        t, x, y = make()
        bundle = {k: v.train_one(t, k, 9331, lambda _: None, 3) for k in r.METHODS}
        buf = io.BytesIO()
        torch.save(bundle, buf)
        buf.seek(0)
        bundle = torch.load(buf, map_location="cpu", weights_only=True)
        for role in r.ONLINE:
            live = v.Decision(role, bundle)
            offline = v.choose(role, v.model_set(role, bundle), *v.fit.inputs(t)).numpy()
            v.evaluate(t, role, bundle)
            for idx in range(t.n):
                i, s, j = idx // 4, (idx % 4) // 2, idx % 2
                q = live.select(x[i, j], n.MENU)
                if q["wait_ms"]:
                    q = live.select(x[i, j], n.MENU, y[i, s, j], 76)
                self.assertEqual(q["name"], n.MENU[offline[idx]]["name"])

    def test_late_null(self):
        import copy

        t, _, _ = make()
        u = copy.deepcopy(t)
        u.later[:] = u.x
        self.assertTrue(v.allows(v.opportunity(t, u), True))
        with self.assertRaises(ValueError):
            v.opportunity(t, t)
        t.score[:] = 1
        self.assertFalse(v.allows(v.opportunity(t, u), True))

    def test_pulse(self):
        for ph in ("early", "late"):
            for sign in (1, -1):
                data = SimpleNamespace(xfrc_applied=np.zeros((1, 6)), time=0.0)
                joint = SimpleNamespace(before_physics=lambda *_: True, after_physics=lambda *_: None)
                w = SimpleNamespace(
                    ticks=10,
                    model=SimpleNamespace(body=lambda _: SimpleNamespace(id=0)),
                    joint=joint,
                    data=data,
                )
                pulse.attach(w, 10, 260, ph, sign, 28)
                force = []
                for j in range(4000):
                    data.time = 0.02 + 0.0002 * j
                    self.assertTrue(joint.before_physics(0.0002, "test"))
                    force.append(data.xfrc_applied[0, 1])
                    joint.after_physics(0.0002, None)
                    self.assertEqual(data.xfrc_applied[0, 1], 0.0)
                self.assertEqual(np.count_nonzero(force), 300)
                self.assertEqual(np.flatnonzero(force)[0], 2500 + pulse.START[ph])
                self.assertAlmostEqual(sum(force) * 0.0002, sign * 28 * 0.060 * 2 / np.pi, 4)

    def test_dependency(self):
        j = r.build()["rows"]
        self.assertEqual(len(j), 488)
        self.assertEqual(len(set(j)), 488)
        self.assertEqual(sum(i["positions"] for i in j.values()), 11008)
        self.assertEqual(len(j[r.PILOT]["needs"]), 64)
        self.assertEqual(len(j[r.INPUT]["needs"]), 192)
        self.assertTrue(
            all(
                v["needs"] == [r.LOCK]
                for v in j.values()
                if v["kind"] == "control" and v["args"][1] == "test"
            )
        )


if __name__ == "__main__":
    unittest.main()
