"""Small tests of reset boundaries, no-action controls, gates and actor gradients."""

import unittest
import numpy as np
import torch
from p13 import teacher, course, score
from p07.common import check


class Tests(unittest.TestCase):
    def test_reset(self):
        x = torch.arange(64.0).view(-1, 1).repeat(1, 6)
        done = torch.zeros(64, dtype=torch.bool)
        done[13] = True
        y = teacher.targets(x, done, 2, True)
        self.assertEqual(y.shape, (64, 21))
        self.assertEqual(y[1, 6], 9)
        self.assertEqual(y[1, 12], 0)
        self.assertEqual(y[0, 12], 20)
        self.assertEqual(y[5, 6], 13)
        self.assertEqual(y[7, 6], 0)
        self.assertEqual(y[13, 19], 0)
        self.assertEqual(y[-1, 18:].tolist(), [1.0, 0.0, 0.0])
        short = teacher.targets(x, done, 2, False)
        self.assertTrue(torch.equal(short[:, 18:], y[:, 18:]))
        self.assertTrue(torch.equal(short[0, :6], short[0, 12:18]))

    def test_gradient(self):
        torch.manual_seed(45)
        aux = torch.nn.Linear(16, 18)
        trunk = torch.nn.Linear(6, 4)
        x = torch.rand(32, 6)
        y = teacher.targets(x, torch.zeros(32, dtype=torch.bool), 1, True)
        a = torch.randn(32, 12)

        def run(b, flag):
            return teacher.loss(aux, trunk, x, b, y, flag)

        self.assertEqual(run(a, False).item(), run(-a, False).item())
        self.assertNotEqual(run(a, True).item(), run(-a, True).item())
        run(a, True).backward()
        self.assertTrue(trunk.weight.grad.norm().item() > 0)

    def test_domains(self):
        for t in "ghljd":
            course.setup(t)
            self.assertEqual(len(set(course.groups(0))), 8)
            for arm in course.ARMS:
                reward, mode = course.factors(arm)
                self.assertIn(mode, course.MODES)
                self.assertEqual(reward, "matched")

    def test_credit(self):
        x = torch.ones(4)
        z = torch.tensor([False, True, False, False])
        h = torch.tensor([False, False, True, False])
        self.assertTrue(torch.equal(x, teacher.phase_advantage(x, z, h, False, False)))
        y = teacher.phase_advantage(x, z, h, True, True)
        self.assertAlmostEqual(float(y.mean()), 1.0, places=6)
        self.assertAlmostEqual(float(y[1] / y[0]), 2.0)
        self.assertAlmostEqual(float(y[2] / y[0]), 3.0, places=5)
        course.setup("d")
        self.assertEqual(
            len({(teacher.extra(a)["_halt"], teacher.extra(a)["_restart"]) for a in course.ARMS}), 4
        )

    def test_transfer(self):
        m = np.zeros((12, 8, 3, 7))
        self.assertEqual(score.choose_domain(m), "narrow")
        m[:, 6, :, 0] = 0.05
        self.assertEqual(score.choose_domain(m), "wide6")
        m[:, 6, :, 2] = 0.02
        self.assertEqual(score.choose_domain(m), "narrow")

    def test_continuation(self):
        def effect(x):
            return dict(delta_pp=[x, 0, 0], win=8)

        def row(x):
            return dict(
                future_minus_current_action=effect(x),
                future_action_minus_state=effect(x),
                effects={"3": effect(0)},
            )

        self.assertTrue(score.extension(row(1.0)))
        self.assertFalse(score.extension(row(-1.0)))


def linux_check():
    """Use actual project bindings with CPU tensors only. No simulation or training ticket."""
    from p08 import v3_many, fast_vector
    from p13 import gpu
    from p10.eval import schedule
    from p03 import cmd_eval
    from unittest.mock import patch
    import os

    tr = os.environ["P13_TRACK"]
    course.setup(tr)
    report = v3_many.Report(True, True, True)
    report.supervision_edit = teacher.edit_supervision
    compiled = v3_many._driver(report).__globals__["_lane"]
    independent = teacher.solo(fast_vector._lane)
    for fn in (compiled, independent):
        check("_p13_targets" in fn.__code__.co_names, "teacher not installed")
    with patch.object(cmd_eval, "NEW_SEED", gpu.DRAW):
        x = cmd_eval.matrix("commands")
        for p in ("now", "straight", "same", "lag60"):
            schedule(p, x)
    i = torch.arange(512)
    for j in (0, 3):
        snapshots = []
        for mode in course.MODES:
            draw, command = course.functions(mode)
            v = draw(i, i * 0 + j, course.SEEDS[0])
            check(torch.equal(v[::2, 6], -v[1::2, 6]) and torch.equal(v[::2, 2], -v[1::2, 2]), "mirror")
            for tick in [0, 210, 300, 400]:
                action = command(v, i * 0 + tick)
                check(
                    action.shape == (512, 3) and torch.equal(action[::2, 1], -action[1::2, 1]),
                    "turn symmetry",
                )
            snapshots.append(v.numpy().tobytes())
        check(len(set(snapshots)) == len(course.MODES), "schedule identity")
    print(tr, "graph template, command clock and mirrors passed")


if __name__ == "__main__":
    unittest.main()
