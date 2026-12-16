"""CPU-only interface and estimator-clock checks. No simulator or server needed."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .learn_data import _one, validate_menu
from .native_measure import events_from_clocks, learning
from .native_plan import (
    CARDS,
    CHOICES,
    MENU,
    PHASES,
    REF,
    Z,
    arms,
    conditioned,
    config,
    history,
    job,
    multi,
    timing_decision,
    utility,
)
from .native_policy import choose, hold
from .native_summary import phase_summary
from .wbc import adjust, available, available_tick, feedback_delta, winner


def mockpanel(phase):
    rows = {}
    pairs = {}
    rng = np.random.default_rng(52)
    for card in CARDS:
        obs = rng.standard_normal(217).astype("f4")
        later = rng.standard_normal(217).astype("f4")
        h0, h1 = [rng.uniform(0, 70, (4, 4)).astype("f4") for _ in (0, 1)]
        obs[Z] = h0[-1]
        later[Z] = h1[-1]
        for label in arms(phase):
            name = card + "-" + label
            choice = label if label in CHOICES else REF
            wait = CHOICES[choice]["wait_ms"]
            receive = later if wait else obs
            used = conditioned(receive, obs, choice)
            selector = {
                "first": obs.tolist(),
                "first_history": h0.tolist(),
                "t0": 500,
                "selected": choice,
                "received": receive.tolist(),
                "used": used.tolist(),
                "received_history": (h1 if wait else h0).tolist(),
                "tick": 500 + wait // 2,
                "inference": [],
            }
            fb = {
                "eligible": 1,
                "accepted": 1,
                "applied": 1,
                "corrected": 0,
                "preview_verified": 1,
                "return_available": 0,
                "screened": 0,
                "overrun_fallback": 0,
            }
            rows[name] = {
                "selector": selector,
                "score": 1.0 + 0.01 * (choice == "fresh_base"),
                "success": True,
                "risk": False,
                "multi": [0.4, 0.5, None],
                "feedback": fb,
                "latency_full": {},
                "latency_replan": {},
                "completed": True,
                "net_m": 0.6,
                "post_work_J": 15.0,
                "full_slip_m": 0.07,
                "post_20ms_Ns": 1.3,
                "post_single_N": 180.0,
                "first_event": {"lift_ms": 175},
            }
            if label != REF:
                pairs[name] = {
                    "reference": REF,
                    "contrast": {
                        "command_ms": 0,
                        "first_event_pair": True,
                        "command_before_both": True,
                        "reaction_before_both": True,
                        "risk_changed": False,
                    },
                }
    return {"rows": rows, "pairs": pairs}


class NativeTests(unittest.TestCase):
    def test_cardinality(self):
        names = set()
        total = 0
        for phase, parents in PHASES.items():
            for i in parents:
                spec = config(i, phase)
                self.assertEqual(spec, config(i, phase))
                json.dumps(spec, allow_nan=False)
                self.assertEqual(spec["planned"], 42 if phase == "test" else 30)
                self.assertEqual(
                    len({(k, c) for k, cards in spec["batches"] for c in cards}), spec["planned"]
                )
                names.add(spec["job"])
                total += spec["planned"]
        self.assertEqual(len(names), 224)
        self.assertEqual(total, 7488)
        self.assertRaises(ValueError, job, 1008, "cal")
        self.assertEqual([r["name"] for r in validate_menu(MENU, True)], list(CHOICES))

    def test_no_future(self):
        w = np.arange(404.0).reshape(101, 4)
        c = SimpleNamespace(
            start_tick=90, origin=0, ready_mask=np.ones(101, bool), outputs={"median": w}
        )
        x = np.zeros(217, "f4")
        x[Z] = w[90]
        base = history(c, x)
        w[91:] = np.nan
        self.assertEqual(base, history(c, x))
        c.ready_mask[60] = False
        self.assertRaises(ValueError, history, c, x)
        y = x.copy() + 4.0
        self.assertEqual(list(np.flatnonzero(conditioned(y, x, "stale_base") != y)), Z)
        self.assertTrue(np.array_equal(y, conditioned(y, x, "fresh_base")))

        def action_map(k, a):
            return np.r_[a[:3], 0.075 + 0.025 * np.tanh(a[3])]

        self.assertAlmostEqual(hold(action_map)[1][3], 0.076)

    def test_delay(self):
        self.assertEqual(available_tick(23, 2_000_001), 25)
        x = {"tick": 23, "available_tick": 25, "lift": 2, "pair": [0, 3]}
        for tick, lift, pair in [(24, 2, [0, 3]), (25, 3, [0, 3]), (25, 2, [1, 2]), (44, 2, [0, 3])]:
            self.assertIsNone(available([x], tick, pair, lift))
        self.assertIs(available([x], 25, [0, 3], 2), x)
        self.assertEqual(timing_decision("fresh_late", True, 2_000_001), ("fresh_base", True))
        self.assertEqual(timing_decision("fresh_late", False, 2_000_001), (REF, True))
        self.assertEqual(timing_decision("fresh_late", True, 2_000_000), ("fresh_late", False))
        self.assertRaises(ValueError, timing_decision, "stale_late", False, 0)
        self.assertRaises(ValueError, timing_decision, "instant_base", True, 0)
        model = SimpleNamespace(select=lambda *a, **k: {"name": "fresh_late", "wait_ms": 76})
        rec = {"first": [0.0] * 217, "first_history": None, "inference": []}
        with patch("p09.native_policy.perf_counter_ns", side_effect=[0, 2_000_001]):
            self.assertEqual(choose(model, rec, np.zeros(217), None, False), REF)
        self.assertTrue(rec["inference"][0]["late"])

    def test_feedback(self):
        plan = np.zeros((4, 3))
        plan[[0, 3], 2] = [80, 55]
        actual = plan.copy()
        actual[0, 2] -= 22.0
        box = np.tile([-1.0, 1.0], (12, 1))
        old = np.array([0, 3])
        x = feedback_delta(plan, actual, np.zeros((10, 12)), box * 20, np.zeros(12), box, old)
        self.assertEqual(x["delta_N"], 4.0)
        n = 8
        q = np.zeros(12 * (2 * n + 1))
        g = adjust(q, n, 2, old, 0.125, x["delta_N"])
        self.assertEqual(np.count_nonzero(g), 4)
        self.assertEqual(float(g.sum()), 0.0)
        self.assertTrue(np.array_equal(g[12 * (n + 1) :].reshape(n, 4, 3)[0, old, 2], [1.0, -1.0]))
        self.assertFalse(q.any())
        self.assertRaises(ValueError, adjust, q, n, 0, old, 0.125, x["delta_N"])
        self.assertEqual(winner({"ok": False}, {}), 0)
        self.assertEqual(winner({"ok": True, "return_cost": 2.0}, {"ok": False}), 1)
        self.assertEqual(winner({"ok": True, "return_cost": 2.0}, {"ok": True, "return_cost": 1.0}), 2)

    def test_early_censoring(self):
        clock = {
            "post_lifts": [
                {"legs": ["FL", "RR"], "lift_ms": 20.0, "confirmed_ms": 80.0, "incomplete": False},
                {"legs": ["FR", "RL"], "lift_ms": 90.0, "confirmed_ms": None, "incomplete": True},
            ]
        }
        f = np.zeros((500, 4))
        f[100:400, 1] = 100.0
        events = events_from_clocks(clock, f)
        self.assertEqual(multi(events), [0.4, None, None])
        self.assertEqual(utility(False, None, None, None, None, None), -2.0)
        self.assertRaises(ValueError, utility, True, 0.4, 18, 0.2, 2.0, None)

    def test_native_learning_summary(self):
        p = mockpanel("test")
        paper = learning(1312, "test", p["rows"])
        self.assertEqual(paper["twin_max_abs_score"], 0.0)
        for c in paper["cards"]:
            self.assertEqual(len(c["rows"]), 9)
            self.assertTrue(_one(1312, c)["mature"])
        missing = {"rows": {}, "pairs": {}, "parent": 1313, "reason": "no registered entry"}
        self.assertEqual(learning(1313, "test", {})["cards"], [])
        result = phase_summary([p, missing], "test")
        self.assertEqual(result["system_positions"], 80)
        self.assertEqual(result["actual_positions"], 40)
        self.assertAlmostEqual(
            result["comparisons"]["fresh_base_minus_instant_base"]["utility"]["mean"], 0.005
        )
        self.assertEqual(result["arms"]["two_live"]["conditional_impulses"][2]["observed"], 0)
        json.dumps(result, allow_nan=False)
        p["rows"]["short_brake-fresh_base"]["selector"]["first"][0] += 1.0
        self.assertRaises(ValueError, learning, 1312, "test", p["rows"])


if __name__ == "__main__":
    unittest.main()
