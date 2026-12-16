"""Local CPU harness. Synthetic fixtures exercise production decision and sealing APIs.
No server connection, rollout, weight from P08, placement or persistent fixture.
"""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from . import learn
from .learn_data import (
    CARDS,
    DIM,
    KINDS,
    MENU,
    PHASES,
    Z,
    _one,
    features,
    load_tables,
    write,
)
from .learn_eval import evaluate
from .learn_fit import fit, restore
from .model import CandidateModel, OptionPolicy, Rollout
from .native_measure import learning
from .native_plan import MENU as NATIVE_MENU
from .native_plan import conditioned
from .native_policy import choose


def fixture(i, phase, constant=False):
    rng = np.random.default_rng(i)
    raw = {}
    if i % 31 == 0:
        return learning(i, phase, {})
    for idx, card in enumerate(CARDS):
        a = rng.standard_normal(217).astype("f4")
        b = rng.standard_normal(217).astype("f4")
        a[-3:] = [1, 1, 1]
        b[-3:] = [1, 0, 1]
        h0 = rng.uniform(0, 80, (4, 4)).astype("f4")
        h1 = rng.uniform(0, 80, (4, 4)).astype("f4")
        a[Z] = h0[-1]
        b[Z] = h1[-1]
        valid = (i % 29) != 0
        maturity = (i % 23) != 0
        for k, r in enumerate(MENU):
            waited = r["wait_ms"] == 76
            issued = valid and (not waited or maturity)
            recv = b if waited else a
            used = conditioned(recv, a, r["name"])
            selector = {
                "first": a.tolist() if valid else None,
                "t0": 0 if valid else None,
                "first_history": h0.tolist() if valid else None,
                "selected": r["name"] if valid else None,
                "received": recv.tolist() if issued else None,
                "used": used.tolist() if issued else None,
                "received_history": (h1 if waited else h0).tolist() if issued else None,
            }
            move = k % 3
            u = float(
                0.8
                + 0.05 * ((k in (0, 4)) == bool(a[0] > 0))
                - 0.01 * move
                + 0.005 * (k // 3 == 1 and idx == 0)
            )
            if constant:
                u = 1.0
            success = issued
            shift = 0.01 * k if issued and not constant else 0.0
            raw[card + "-" + r["name"]] = {
                "selector": selector,
                "score": u if success else -2.0,
                "success": success,
                "multi": [0.35 + shift, 0.5 + shift, 0.6 + shift if i % 5 != 0 else None]
                if issued
                else [None] * 3,
                "risk": bool(i % 2 == 0 and k == 4 and not constant) if issued else None,
            }
        raw[card + "-twin"] = raw[card + "-instant_base"].copy()
    return learning(i, phase, raw)


def make(root, phase, constant=False):
    paths = []
    for i in PHASES[phase]:
        path = root / f"P04-dev-P9-native-{phase}-{i}"
        path.mkdir()
        write(path / "learning.json", fixture(i, phase, constant))
        paths.append(path)
    return paths


def worker(root, kind, seed, parents, models=()):
    out = root / learn._job(kind, seed)
    out.mkdir()
    r = learn.run(out, kind, seed, parents, models)
    write(out / "result.json", dict(r, id=out.name))
    return out, r


class NativeLearningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_registration_and_bad_prefix(self):
        self.assertEqual(MENU, NATIVE_MENU)
        c = fixture(1008, "dev")["cards"][0]
        _one(1008, c)
        c["rows"][4]["received"][1] += 1
        with self.assertRaises(ValueError):
            _one(1008, c)
        d = fixture(1008, "dev")["cards"][1]
        d["rows"][0]["action"] = [0.1, 0.2, 0.3, 0.4]
        with self.assertRaises(ValueError):
            _one(1008, d)

    def test_counterfactual_gate_and_no_future(self):
        torch.manual_seed(55)
        x = torch.randn(4, DIM)
        z = torch.randn(4, DIM)
        m = OptionPolicy("ppo_aux")
        a = m(x, z)
        b = m(x, z + 4)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1][:, 0], b[1][:, 0]))
        self.assertFalse(torch.equal(a[1][:, 1], b[1][:, 1]))
        r = Rollout(
            m, x, z, torch.randn(4, 9), torch.tensor([False, True, True, True]), torch.ones(4), 1.0
        )
        loss, kl = r.loss(m)
        self.assertAlmostEqual(0.0, float(kl.detach()), places=6)
        loss.backward()
        self.assertGreater(float(m.values.weight.grad.abs().sum()), 0.0)
        self.assertTrue(bool((r.gate < 2).all() and (r.action < 3).all()))
        c = fixture(1008, "dev")["cards"][0]
        base = features(c["first"], c["history"])
        c["first"][160:204] = [123.0] * 44
        self.assertTrue(np.array_equal(base, features(c["first"], c["history"])))

    def test_physics_action_conditioning(self):
        x = torch.randn(8, DIM)
        m = CandidateModel("transformer").eval()
        baseline, p = m(x)
        replay, q = m(x, m.actions[[2, 3, 5, 0, 4, 1]])
        torch.testing.assert_close(replay, baseline[:, [2, 3, 5, 0, 4, 1]])
        torch.testing.assert_close(q, p[:, [2, 3, 5, 0, 4, 1]])
        no_action = CandidateModel("noaction").eval()
        self.assertLess(float(no_action(x)[0].detach().abs().max()), 1.0e-5)

    def test_deploy_and_isolation(self):
        ranges = {"dev": range(1008, 1026), "cal": range(1200, 1212), "test": range(1312, 1321)}
        short = lambda t, k, s, l: fit(t, k, s, l, steps=3)
        with (
            TemporaryDirectory() as tmp,
            patch.dict(PHASES, ranges),
            patch.object(learn, "SEEDS", (9011, 9012)),
            patch.object(learn, "fit", short),
        ):
            root = Path(tmp)
            dev = make(root, "dev")
            cal = make(root, "cal")
            blind = make(root, "test")
            with self.assertRaises(ValueError):
                load_tables([*dev, blind[0]], ["dev"])
            with self.assertRaises(ValueError):
                load_tables(dev[:-1], ["dev"])
            paths = []
            for kind in KINDS:
                for seed in learn.SEEDS:
                    d, trained = worker(root, kind, seed, dev + cal)
                    self.assertGreater(trained["optimizer_steps"], 0)
                    paths.append(d)
            frozen, s = worker(root, "select", 0, dev + cal, paths)
            self.assertEqual(s["status"], "selected")
            example = fixture(1008, "dev")["cards"][0]
            for role in learn.ROLES:
                actor = learn.load_model(frozen, role)
                obs = np.array(example["first"])
                args = {"first": obs, "menu": MENU, "history": example["history"]}
                proposal = actor.select(**args)
                self.assertIn(proposal["wait_ms"], [0, 76])
                self.assertFalse(proposal["name"].startswith("stale"))
                self.assertEqual(
                    proposal["name"], actor.select(obs, MENU[::-1], history=example["history"])["name"]
                )
                logs = {"first": example["first"], "first_history": example["history"], "inference": []}
                choose(actor, logs, obs, example["history"], False)
                self.assertEqual(1, len(logs["inference"]))
                with self.assertRaises(ValueError):
                    actor.select(**args, received=obs)
                packet = example["rows"][3]
                second = actor.select(
                    **args, received=packet["received"], wait_ms=76, received_history=packet["history"]
                )
                self.assertEqual(76, second["wait_ms"])
            out, r = worker(root, "test", 0, blind, [frozen])
            self.assertEqual(18, r["test"]["cards"])
            self.assertIn("joint", r["methods"])
            self.assertTrue((out / "timing.json").is_file())
            self.assertEqual(18, len(json.loads((out / "choices.json").read_bytes())))
            (frozen / "deploy.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                learn.load_model(frozen, "fixed")

    def test_no_trainable_parent(self):
        ranges = {"dev": range(1008, 1011), "cal": range(1200, 1203), "test": range(1312, 1315)}
        with (
            TemporaryDirectory() as tmp,
            patch.dict(PHASES, ranges),
            patch.object(learn, "SEEDS", (9011,)),
        ):
            root = Path(tmp)
            groups = {phase: make(root, phase) for phase in ranges}
            for phase, paths in groups.items():
                for parent, path in zip(ranges[phase], paths):
                    write(path / "learning.json", learning(parent, phase, {}))
            train = groups["dev"] + groups["cal"]
            all_models = []
            for k in KINDS:
                path, r = worker(root, k, 9011, train)
                self.assertEqual(r["status"], "diagnostic_only")
                all_models.append(path)
            frozen, r = worker(root, "select", 0, train, all_models)
            self.assertFalse(r["joint_active"])
            decision = learn.load_model(frozen, "joint").select([0.0] * 217, MENU)
            self.assertTrue(decision["fallback"])
            self.assertEqual("instant_base", decision["name"])
            _, report = worker(root, "test", 0, groups["test"], [frozen] + all_models)
            self.assertEqual(report["test"]["no_first"], 6)
            self.assertEqual(report["methods"]["joint"]["success"], 0)
            self.assertEqual(report["methods"]["joint"]["mean"], -2.0)

    def test_censoring_and_no_risk(self):
        with TemporaryDirectory() as tmp, patch.dict(PHASES, {"dev": range(1008, 1026)}):
            t = load_tables(make(Path(tmp), "dev", True), ["dev"])[0]["dev"]
            self.assertEqual(0, t.summary()["risk_flip_parents"])
            self.assertGreater(int(np.isnan(t.multi).sum()), 0)
            r, idx = evaluate(t, restore(fit(t, "noaction", 9011, lambda _: None, 2)), 2)
            self.assertTrue((idx == 2).all())
            self.assertEqual(r["total"], 36)


def full_smoke():
    """Optional complete 224-parent, 42-final-weight synthetic integration run."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        dev = make(root, "dev")
        cal = make(root, "cal")
        test = make(root, "test")
        paths = []
        for kind in KINDS:
            for seed in learn.SEEDS:
                path, trained = worker(root, kind, seed, dev + cal)
                paths.append(path)
                print("synthetic", kind, seed, trained["optimizer_steps"], flush=True)
        frozen, selection = worker(root, "select", 0, dev + cal, paths)
        out, report = worker(root, "test", 0, test, [frozen])
        if len(paths) != 42 or report["test"]["cards"] != 128:
            raise ValueError("incomplete synthetic evaluation")
        print(
            json.dumps(
                {
                    "synthetic_only": True,
                    "selected": selection["selected"],
                    "test_cards": report["test"]["cards"],
                    "timing": json.loads((out / "timing.json").read_bytes()),
                }
            )
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--full-smoke"]:
        full_smoke()
    else:
        unittest.main()
