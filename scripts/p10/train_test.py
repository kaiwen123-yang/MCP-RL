"""CPU-only P10 command tests. No server access, optimization or simulation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from p06 import train as old
from p07.objectives import Rewards
from p09.reward import bonus_function

from p10 import curriculum as c
from p10 import eval_plan, train


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ids = torch.arange(512)
        cls.serial = cls.ids // 2 % 23
        cls.seed = 8511

    def plans(self, mode, seed=None):
        draw, command = c.functions(mode)
        return draw(self.ids, self.serial, seed or self.seed), command

    def test_matrix(self):
        self.assertEqual(c.SEEDS, eval_plan.SEEDS)
        self.assertEqual(train.ARMS, eval_plan.ARMS)
        self.assertEqual(len({v for i in range(12) for v in train.groups(i)}), 96)
        self.assertNotIn(c.PROBE_SEED, c.SEEDS)
        for i in (-1, 12, 1.5, True):
            with self.assertRaises(ValueError):
                train.groups(i)
        with self.assertRaises(ValueError):
            c.functions("other")
        with self.assertRaises(ValueError):
            c.factors("unknown")

    def test_exact_base(self):
        for s in (*c.SEEDS, c.PROBE_SEED):
            x, cmd = self.plans("base", s)
            self.assertTrue(torch.equal(x, old.draw(self.ids, self.serial, s)))
            self.assertIs(cmd, old.command)
            self.assertEqual(x.shape, (512, 10))
            t = self.ids.long()
            self.assertTrue(torch.equal(cmd(x, t), old.command(x, t)))

    def test_factors_and_pairing(self):
        for s in (*c.SEEDS, c.PROBE_SEED):
            b, t, w, x = [self.plans(m, s)[0] for m in c.MODES]
            self.assertTrue(torch.equal(b[:, :9], t[:, :9]))
            self.assertTrue(torch.equal(x[:, :9], w[:, :9]))
            self.assertTrue(torch.equal(x[:, 9:], t[:, 9:]))
            self.assertTrue(torch.equal(w[:, [1, 2, 3, 7, 8, 9]], b[:, [1, 2, 3, 7, 8, 9]]))
            self.assertTrue(((w[:, 0] == b[:, 0]) | ((w[:, 0] >= 0.25) & (w[:, 0] <= 0.28))).all())
            self.assertTrue(((w[:, 5] == 0) | ((w[:, 5] >= 3.33) & (w[:, 5] <= 10.0))).all())
            self.assertTrue(
                ((w[:, 6] == 0) | ((w[:, 6].abs() >= 0.006) & (w[:, 6].abs() <= 0.015))).all()
            )
            self.assertTrue(((w[:, 4] - w[:, 3] >= 20) & (w[:, 4] - w[:, 3] <= 100)).all())
            for plan in [b, t, w, x]:
                self.assertTrue(torch.equal(plan[::2, [2, 6]], -plan[1::2, [2, 6]]))
                same = [0, 1, 3, 4, 5, 8, 9] + ([10] if plan.size(1) > 10 else [])
                self.assertTrue(torch.equal(plan[::2, same], plan[1::2, same]))
                self.assertTrue(
                    torch.allclose(plan[1::2, 7] - plan[::2, 7], torch.full((256,), torch.pi))
                )
                self.assertTrue((plan[:, 4] + plan[:, 9] + 145 <= 600).all())
            self.assertTrue(set(t[:, 10].tolist()) == {-1, 0, 1})
            self.assertTrue(set((t[:, 9] - b[:, 9]).tolist()) == {0, 45})

    def test_no_future_leak_and_turn_duration(self):
        for plain, turn in [("base", "turn"), ("wide", "both")]:
            b, old_cmd = self.plans(plain)
            x, cmd = self.plans(turn)
            release = x[:, 4].long()
            onset = release + x[:, 9].long()
            windows = [
                x[:, 3].long() - 1,
                release - 1,
                release,
                release + 7,
                release + 8,
                onset - 1,
                onset,
                onset + 144,
                onset + 145,
            ]
            for k in windows:
                y = cmd(x, k)
                self.assertEqual(y.shape, (512, 3))
                self.assertTrue(torch.equal(y[:, [0, 2]], old_cmd(b, k)[:, [0, 2]]))
                active = (k >= onset) & (k < onset + 145)
                self.assertTrue(torch.equal(y[active, 1], (x[:, 2] * x[:, 10])[active]))
                self.assertEqual(int(y[(k >= release) & ~active, 1].count_nonzero()), 0)
                self.assertTrue(torch.equal(y[::2, 1], -y[1::2, 1]))
            self.assertTrue(torch.equal(cmd(x, release - 1), old_cmd(b, release - 1)))
            self.assertTrue(torch.equal(cmd(x, release)[:, 2], torch.ones_like(x[:, 0])))
            self.assertTrue(torch.equal(cmd(x, release + 8)[:, 2], torch.zeros_like(x[:, 0])))
            # A change in the pending direction is invisible before it takes effect.
            other = x.clone()
            other[:, 10] *= -1
            self.assertTrue(torch.equal(cmd(x, onset - 1), cmd(other, onset - 1)))

    def test_asynchronous_resets_are_local(self):
        pick = torch.tensor([16, 491, 24, 492, 9, 25, 39, 2])
        for m in c.MODES:
            draw, _ = c.functions(m)
            rng = torch.random.get_rng_state().clone()
            old_plan = draw(self.ids, self.serial, self.seed)
            next_plan = draw(self.ids, self.serial + 1, self.seed)
            copy = old_plan.clone()
            copy[pick] = draw(self.ids[pick], self.serial[pick] + 1, self.seed)
            mask = torch.ones(512, dtype=torch.bool)
            mask[pick] = False
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertTrue(torch.equal(copy[mask], old_plan[mask]))
            self.assertTrue(torch.equal(copy[pick], next_plan[pick]))
            self.assertEqual(len(draw(self.ids[:0], self.serial[:0], self.seed)), 0)

    def test_log_and_weight_guards(self):
        from p07.common import sha

        from p10.train_summary import read_history

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = []
            counts = {"falls": 0, "stop": 5, "warn_any": 0, "exchange_events": 7, "locked_windows": 3}
            for i in range(1, 513):
                row = {
                    "update": i,
                    "optimizer_steps": 32 * i,
                    "policy_decisions": 16384 * i,
                    "physics_steps": 1638400 * i,
                    "feedback_steps": 163840 * i,
                    "counts": counts,
                    "speed_mae": 0.1,
                    "heading_mae": 0.2,
                    "abs_lateral": 0.13,
                    "curvature_rad2": 0.001,
                    "mean_reward": 2.0,
                    "grad_norm": 1.25,
                }
                if i == 1 or i % 64 == 0:
                    f = folder / f"update-{i:06d}.pt"
                    f.write_text(str(i))
                    row["checkpoint"] = {"name": f.name, "sha256": sha(f)}
                rows.append(json.dumps(row))
            trace = folder / "progress.jsonl"
            trace.write_text("\n".join(rows))
            endpoint = {
                "totals": {key: x * 512 for key, x in counts.items()},
                "final_sha": sha(folder / "update-000512.pt"),
            }
            curve = read_history(folder, endpoint)
            self.assertEqual(len(curve), 16)
            self.assertEqual(curve[0]["first"], 1)
            self.assertEqual(curve[-1]["last"], 512)
            self.assertEqual(curve[-1]["exchange_count"], 32 * 7)
            (folder / "update-000128.pt").write_text("altered")
            with self.assertRaises(ValueError):
                read_history(folder, endpoint)
            trace.write_text("\n".join(rows[1:]))
            with self.assertRaises(ValueError):
                read_history(folder, endpoint)

    def test_reset_scope(self):
        from p10.train_reset import coverage

        idx = torch.arange(512)
        h = c.functions("base")[0](idx, torch.zeros_like(idx), c.PROBE_SEED)[:, 8]
        reached = (h <= 384).long()
        record = coverage(reached, h, int(reached.sum()), 384)
        self.assertTrue(record["covered"])
        self.assertLess(record["due"], 512)
        self.assertGreater(record["due"], 0)
        self.assertFalse(coverage(reached, h, 0, 384)["covered"])
        self.assertFalse(coverage(reached, h, 1, 256)["covered"])
        reached[torch.nonzero(reached).flatten()[0]] = 0
        self.assertEqual(coverage(reached, h, 1, 384)["missing"], 1)

    def test_coverage_and_frozen_reward(self):
        s = torch.arange(512) % 40
        for m in c.MODES:
            x = c.census(m, 8511, s)
            self.assertEqual(x["assigned"], 512 + int(s.sum()))
            self.assertEqual(x["assigned"], x["short"] + x["standard"] + x["long"])
            self.assertEqual(
                x["assigned"], sum(x[k] for k in ("clean", "down_only", "bias_only", "combined"))
            )
            for key in ("short", "long", "combined", "high_speed"):
                self.assertEqual(x[key] > 0, m in ("wide", "both"))
            self.assertEqual(x["direction"]["straight"] > 0, m in ("turn", "both"))
            self.assertEqual(x["late_turn"] > 0, m in ("turn", "both"))
        xy = torch.zeros((10, 8, 2))
        xy[-1, :, 0] = 0.1
        stopped = torch.tensor([False, False, True, True] * 2)
        term = torch.tensor([False, True] * 4)
        for a in c.ARMS:
            rew, _ = c.factors(a)
            fn = bonus_function(rew, c.BETA)
            val, locked = fn(Rewards(8, "cpu"), None, None, stopped, xy, torch.ones(8), term)
            effect = 160 * 0.01 if rew == "peak" else c.BETA * 0.001
            exp = torch.tensor([1.6, 0, 0.35 * torch.exp(torch.tensor(-effect)), 0] * 2)
            self.assertTrue(torch.allclose(val, exp))
            self.assertEqual(int(locked.sum()), 0)


if __name__ == "__main__":
    unittest.main()
