"""P09 one-commit policies, multi-step action ranking, frozen CAL selection.

run() is called once inside a CPU W61 job. The caller owns launch, result.json
and publication. load_model() is for use in an approved native simulation.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from .learn_data import (
    KINDS,
    MENU,
    NAMES,
    PHASES,
    SEEDS,
    check,
    features,
    load_tables,
    sha,
    validate_menu,
    write,
)
from .learn_eval import audit, constant, crossed, evaluate, joint, summary
from .learn_fit import fit, fit_ridge, fusion, pick, restore, ridge, values

ROLES = ("fixed", "ppo", "ppo_aux", "transformer", "joint")
VERSION = "P09-one-commit-v1"
POLICY_KINDS = ("ppo", "ppo_aux", "transformer")
PREFIX = "P04-dev-P9-learn-"


def _job(kind, seed):
    return f"{PREFIX}{kind}-{seed}"


def _load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def _summary(out, status, kind, seed, **fields):
    path = out / "model_card.json"
    result = dict(
        status=status,
        kind=kind,
        seed=seed,
        physical=0,
        positions=0,
        method=VERSION,
        closed_loop=False,
        **fields,
    )
    write(path, result)
    files = {
        p.name: sha(p)
        for p in out.iterdir()
        if p.is_file()
        and p.name
        in (
            "source_manifest.json",
            "model_card.json",
            "model.pt",
            "progress.jsonl",
            "calibration.json",
            "deploy.pt",
            "decision.json",
            "ridge.json",
            "evaluation.json",
            "choices.json",
            "timing.json",
        )
    }
    return dict(result, artifacts=files)


def _fit(out, kind, seed, tables, seals):
    dev, cal = tables["dev"], tables["cal"]
    eligible = bool(dev.summary()["complete_pairs"] >= 8)
    fixed = constant(dev)
    write(out / "source_manifest.json", seals)
    if eligible:
        with (out / "progress.jsonl").open("x", encoding="utf8") as log:

            def record(d):
                log.write(json.dumps(d, sort_keys=True, allow_nan=False) + "\n")
                log.flush()

            ck = fit(dev, kind, seed, record)
    else:
        ck = None
    model_path = out / "model.pt"
    torch.save(
        {
            "version": VERSION,
            "source": sha(out / "source_manifest.json"),
            "kind": kind,
            "seed": seed,
            "checkpoint": ck,
        },
        model_path,
    )
    restored = restore(_load(model_path)["checkpoint"])
    report, choices = evaluate(cal, restored, fixed)
    if ck is not None:
        torch.testing.assert_close(
            torch.as_tensor(choices),
            torch.as_tensor(evaluate(cal, restore(ck), fixed)[1]),
            rtol=0,
            atol=0,
        )
    write(
        out / "calibration.json",
        {
            "development": dev.summary(),
            "calibration": cal.summary(),
            "choice": report,
            "dev_fixed": NAMES[fixed],
            "calibration_rows": audit(cal, {"candidate": choices}),
        },
    )
    return _summary(
        out,
        "trained" if eligible else "diagnostic_only",
        kind,
        seed,
        available=eligible,
        optimizer_steps=ck["updates"] if ck else 0,
        rollbacks=ck["rollbacks"] if ck else 0,
        parameters=ck["parameters"] if ck else 0,
        sampled_events=ck["sampled_events"] if ck else 0,
        calibration_success=report["success"],
        calibration_score=report["mean"],
        selection="Final weights only. Held-out test parents unavailable during fit.",
    )


def _cohort(models, manifest_sha, expected=None):
    paths = {Path(p).name: Path(p) for p in models}
    jobset = {_job(k, s) for k in KINDS for s in SEEDS}
    check(len(models) == len(paths) and set(paths) == jobset, "training job census")
    by_kind = {k: {} for k in KINDS}
    seals = {}
    for kind in KINDS:
        for seed in SEEDS:
            name = _job(kind, seed)
            src = paths[name]
            path = src / "model.pt"
            seals[name] = sha(path)
            if expected is not None:
                check(expected[name] == seals[name], "checkpoint drift")
            if (src / "result.json").is_file():
                receipt = json.loads((src / "result.json").read_bytes())
                check(
                    receipt["id"] == name and receipt["artifacts"]["model.pt"] == seals[name],
                    "checkpoint receipt",
                )
            r = _load(path)
            check(
                (r["version"], r["source"], r["kind"], r["seed"]) == (VERSION, manifest_sha, kind, seed),
                "training provenance",
            )
            ck = r["checkpoint"]
            check(ck is None or (ck["kind"], ck["seed"]) == (kind, seed), "checkpoint role")
            by_kind[kind][seed] = ck
    return by_kind, seals


def _constant_baselines(t, fixed):
    return {NAMES[k]: summary(t, np.full(t.n, k), fixed) for k in range(6)}


def intervention_evidence(out):
    """Count same-event flips before requesting any test parent."""
    from .native_summary import phase_summary

    docs = []
    for i in PHASES["dev"]:
        folder = out.parent / f"P04-dev-P9-native-dev-{i}"
        # Synthetic offline protocol fixtures have no trajectories.
        if not (folder / "native.json").is_file():
            if not (folder / "result.json").is_file():
                return {"eligible": False, "source": "no native event measurements"}
            raise ValueError("missing native observations")
        proof = json.loads((folder / "result.json").read_bytes())
        check(
            proof["native_sha256"] == sha(folder / "native.json") and not proof["blocked"],
            "native DEV seal",
        )
        raw = json.loads((folder / "native.json").read_bytes())
        check(raw["parent"] == i and raw["phase"] == "dev", "foreign parent")
        docs.append(raw)
    h = phase_summary(docs, "dev")
    n = h["parents_with_early_effect"]
    m = h["parents_with_early_common_lift_risk_flip_vs_instant_base"]
    return {
        "eligible": n >= 12 and m >= 8,
        "early_effect": n,
        "early_common_flip": m,
        "parents": len(docs),
    }


def _freeze(out, tables, seals, models):
    same_event = intervention_evidence(out)
    dev, cal = tables["dev"], tables["cal"]
    manifest = out / "source_manifest.json"
    write(manifest, seals)
    by_kind, weights = _cohort(models, sha(manifest))
    fixed = constant(dev)
    base = summary(cal, np.full(cal.n, fixed), fixed)
    candidates = {}
    chosen = {}
    available = all(v is not None for s in by_kind.values() for v in s.values())
    for k, records in by_kind.items():
        all_scores = {s: evaluate(cal, restore(ck), fixed)[0] for s, ck in records.items()}
        candidates[k] = all_scores
        chosen[k] = max(SEEDS, key=lambda s: (all_scores[s]["success"], all_scores[s]["mean"], -s))
    aux = restore(by_kind["ppo_aux"][chosen["ppo_aux"]])
    forecaster = restore(by_kind["transformer"][chosen["transformer"]])
    proposed = joint(cal, aux, forecaster, fixed)
    pair = summary(cal, proposed, fixed)
    d, c = dev.summary(), cal.summary()
    # Diagnostic models are evaluated even when a gate fails. Joint deployment
    # is the only adaptive selection with automatic fixed-rule fallback.
    gates = {
        "models_available": available,
        "dev_pairs": d["complete_pairs"] >= 12,
        "cal_pairs": c["complete_pairs"] >= 8,
        "return_diversity": d["heterogeneous_return_parents"] >= 12 and d["varied_move_parents"] >= 8,
        "physical_contrast": same_event["eligible"] or d["impulse_spread_parents"] >= 12,
        "no_extra_failure": pair["success"] >= base["success"] and pair["harm"] == 0,
        "gain": pair["relative_to_fixed"]["mean"] > max(0.001, dev.eps, cal.eps),
        "beats_matched": pair["relative_to_matched_distribution"]["mean"] > 0.0,
    }
    active = all(gates.values())
    # Keep just the three small inference checkpoints in the deployment bundle.
    # Test audit verifies all 42 immutable originals against the frozen manifest.
    bundle = {
        "version": VERSION,
        "dev_constant": fixed,
        "active": active,
        "available": available,
        "chosen": chosen,
        "actors": {k: by_kind[k][chosen[k]] for k in POLICY_KINDS},
    }
    torch.save(bundle, out / "deploy.pt")
    desc = {
        "version": VERSION,
        "deploy_sha256": sha(out / "deploy.pt"),
        "dev": dev.summary(),
        "cal": cal.summary(),
        "development_and_calibration": sha(manifest),
        "model_sha": weights,
        "dev_constant": NAMES[fixed],
        "chosen": chosen,
        "active": active,
        "available": available,
        "gates": gates,
        "same_event": same_event,
        "risk_supported": same_event["eligible"],
        "rule": "Choose final weights by CAL successes, mean utility, then lower seed. "
        "Retain diagnostic modules. If joint gate fails, choose the dev fixed action.",
    }
    beta = fit_ridge(dev)
    linear = ridge(beta, cal)
    write(out / "ridge.json", beta)
    # Freeze the analytic control alongside the neural selection before test.
    desc["ridge_sha256"] = sha(out / "ridge.json")
    write(out / "decision.json", desc)
    write(
        out / "calibration.json",
        {
            "models": candidates,
            "fixed_arms": _constant_baselines(cal, fixed),
            "ridge": summary(cal, _ridge_pick(linear, fixed), fixed),
            "candidate_joint": pair,
            "deployed_joint": pair if active else base,
        },
    )
    return _summary(
        out,
        "selected",
        "select",
        0,
        available=available,
        joint_active=active,
        gates=gates,
        selected=chosen,
        dev_constant=NAMES[fixed],
        frozen_sha256=sha(out / "decision.json"),
        dev=d,
        cal=c,
    )


def _ridge_pick(scores, fixed):
    return np.where(np.ptp(scores, axis=1) < 1.0e-8, fixed, scores.argmax(1))


def _read_freeze(path):
    folder = Path(path)
    check(folder.name == _job("select", 0), "unregistered learned-policy source")
    file = folder / "decision.json"
    manifest = json.loads(file.read_bytes())
    if (folder / "result.json").is_file():
        r = json.loads((folder / "result.json").read_bytes())
        check(
            r["id"] == folder.name and r["artifacts"]["decision.json"] == sha(file), "decision receipt"
        )
    check(
        manifest["version"] == VERSION and sha(folder / "deploy.pt") == manifest["deploy_sha256"],
        "frozen deploy drift",
    )
    bundle = _load(folder / "deploy.pt")
    check(
        bundle["version"] == VERSION
        and bundle["chosen"] == manifest["chosen"]
        and bundle["active"] == manifest["active"]
        and bundle["available"] == manifest["available"]
        and NAMES[bundle["dev_constant"]] == manifest["dev_constant"],
        "selector drift",
    )
    return manifest, bundle


class Decision:
    """Native B0 interface. No identifiers or labels are accepted as observations."""

    def __init__(self, bundle, role):
        check(role in ROLES, "unknown deployment role")
        self.fixed = bundle["dev_constant"]
        self.role = role
        self.fallback = role != "fixed" and (
            not bundle["available"] or (role == "joint" and not bundle["active"])
        )
        self.reason = (
            ("too_few_train_pairs" if not bundle["available"] else "joint_not_promoted")
            if self.fallback
            else None
        )
        need = (
            []
            if role == "fixed" or self.fallback
            else (["ppo_aux", "transformer"] if role == "joint" else [role])
        )
        self.net = {k: restore(bundle["actors"][k]) for k in need}
        self._prepared = None

    def _prediction(self, first, delayed):
        # Candidate predictions are conditioned only on the first packet.
        # Reuse that same prediction only for its matching held option. No new
        # decision, unrelated scenario or latency prewarm can consume it.
        prior = self._prepared
        self._prepared = None
        if delayed and prior is not None and torch.equal(first, prior[0]):
            return prior[1]
        x = values(self.net["transformer"], first, first)
        if not delayed:
            self._prepared = (first, x)
        return x

    def select(self, first, menu, received=None, wait_ms=None, history=None, received_history=None):
        start = time.perf_counter_ns()
        validate_menu(menu)
        check(wait_ms in (None, 0, 76), "hold duration not in the frozen menu")
        delayed = wait_ms == 76
        check(
            (delayed and received is not None)
            or (not delayed and received is None and received_history is None),
            "illegal observation clock",
        )
        first_tensor = torch.from_numpy(features(first, history))[None]
        late = torch.from_numpy(features(received, received_history))[None] if delayed else first_tensor
        force = None if wait_ms is None else delayed
        if not self.net:
            k = self.fixed if force is None or int(force) == self.fixed // 3 else 3 * int(force)
        elif self.role == "joint":
            y = values(self.net["ppo_aux"], first_tensor, late)
            z = self._prediction(first_tensor, delayed)
            k = int(fusion(y, z, self.fixed, force)[0])
        else:
            out = (
                self._prediction(first_tensor, delayed)
                if self.role == "transformer"
                else values(self.net[self.role], first_tensor, late)
            )
            k = int(pick(out, self.fixed, force)[0])
        latency = (time.perf_counter_ns() - start) * 1.0e-6
        return {
            "name": NAMES[k],
            "wait_ms": MENU[k]["wait_ms"],
            "latency_ms": latency,
            "within_mpc20": bool(latency <= 20.0),
            "within_wbc2": bool(latency <= 2.0),
            "role": self.role,
            "fallback": self.fallback,
            "reason": self.reason,
        }


def load_model(select_dir, role):
    """Initialize once in the native child before the decision clock starts."""
    torch.set_num_threads(1)
    _, bundle = _read_freeze(select_dir)
    actor = Decision(bundle, role)
    x = np.zeros(217, dtype=np.float32)
    for _ in range(3):
        actor.select(x, MENU)
        actor.select(x, MENU, received=x, wait_ms=76)
    return actor


def timing(folder, t, expected):
    """Same first and maturity packets, warm forward latency only.
    Native uses its own measured deadline and tallies missed commands separately.
    """
    timing = {}
    # Cache raw inputs for measuring the public adapter on identical rows.
    packets = []
    for p in t:
        for c in json.loads((Path(p) / "learning.json").read_bytes())["cards"]:
            if c["first"] is not None:
                w = next(v for v in c["rows"] if v["name"] == "fresh_base")
                packets.append((c["first"], c.get("history"), w["received"], w.get("history")))
    for role in ROLES:
        actor = load_model(folder, role)
        before = []
        after = []
        choices = []
        for x, h, w, z in packets:
            v = actor.select(x, MENU, history=h)
            before.append(v["latency_ms"])
            if w is not None:
                held = actor.select(x, MENU, received=w, wait_ms=76, history=h, received_history=z)
                after.append(held["latency_ms"])
                if v["wait_ms"] == 76:
                    v = held
            choices.append(v["name"])

        def describe(a):
            if not a:
                return {"n": 0}
            return {
                "n": len(a),
                "p50_p95_p99_ms": np.quantile(a, [0.5, 0.95, 0.99]).tolist(),
                "max_ms": max(a),
                "above_2ms": sum(x > 2 for x in a),
                "above_20ms": sum(x > 20 for x in a),
            }

        # Forward-vs-batch ties can differ in floating point. Keep counts visible.
        mismatch = sum(a != b for a, b in zip(choices, expected[role]))
        check(len(choices) == len(expected[role]), "mismatched timing sample count")
        timing[role] = {
            "first": describe(before),
            "waiting_packet": describe(after),
            "fallback": actor.fallback,
            "decision_diff_from_batched_score": mismatch,
        }
    return timing


def _test(out, table, parents, seals, models):
    supplied = {Path(p).name: Path(p) for p in models}
    name = _job("select", 0)
    rest = {_job(k, s) for k in KINDS for s in SEEDS}
    check(
        len(models) == len(supplied) and set(supplied) in ({name}, {name} | rest),
        "test expects a sealed selector and optional complete training cohort",
    )
    folder = supplied[name]
    check(all(p.parent == folder.parent for p in supplied.values()), "cross-study checkpoint")
    manifest, bundle = _read_freeze(folder)
    fixed = bundle["dev_constant"]
    check(sha(folder / "ridge.json") == manifest["ridge_sha256"], "linear comparator drift")
    beta = json.loads((folder / "ridge.json").read_bytes())
    original = [folder.parent / k for k in manifest["model_sha"]]
    by_kind, _ = _cohort(original, manifest["development_and_calibration"], manifest["model_sha"])
    all_results = {"fixed": summary(table, np.full(table.n, fixed), fixed)}
    decisions = {"fixed": np.full(table.n, fixed)}
    for k, records in by_kind.items():
        group = {}
        for s, ck in records.items():
            row, decision = evaluate(table, restore(ck), fixed)
            group[str(s)] = row
            decisions[f"{k}-{s}"] = decision
            if s == bundle["chosen"][k]:
                decisions[k] = decision
                all_results[k] = row
        all_results[k + "_all_seeds"] = group
    for s in SEEDS:
        decisions[f"joint-{s}"] = joint(
            table, restore(by_kind["ppo_aux"][s]), restore(by_kind["transformer"][s]), fixed
        )
    all_results["joint_unfiltered_all_seeds"] = {
        str(s): summary(table, decisions[f"joint-{s}"], fixed) for s in SEEDS
    }
    raw = joint(
        table, restore(bundle["actors"]["ppo_aux"]), restore(bundle["actors"]["transformer"]), fixed
    )
    decisions["joint_unfiltered"] = raw
    decisions["joint"] = raw if bundle["active"] else decisions["fixed"]
    decisions["ridge"] = _ridge_pick(ridge(beta, table), fixed)
    for k in ("joint_unfiltered", "joint", "ridge"):
        all_results[k] = summary(table, decisions[k], fixed)
    expected = {k: [NAMES[i] for i in decisions[k][table.valid]] for k in ROLES}
    ordered = sorted(parents, key=lambda f: int(Path(f).name.rsplit("-", 1)[1]))
    clock = timing(folder, ordered, expected)
    write(
        out / "timing.json",
        {"scope": "warm decision only, same packets, no end-to-end timing", "methods": clock},
    )
    write(
        out / "source_manifest.json", {"test": seals, "decision_sha256": sha(folder / "decision.json")}
    )
    write(out / "choices.json", audit(table, decisions))
    write(
        out / "evaluation.json",
        {
            "scope": "Counterfactual lookup, one legal commitment. Real-time native results are separately measured.",
            "selection": manifest["chosen"],
            "deployment_constant": NAMES[fixed],
            "calibration_gate": bundle["active"],
            "constants": _constant_baselines(table, fixed),
            "methods": all_results,
            "matched_seed_contrasts": crossed(table, decisions, SEEDS),
            "cohort": table.summary(),
        },
    )
    compact = {
        k: {
            f: all_results[k][f]
            for f in ("total", "success", "gain", "harm", "mean", "waits", "ex_post_gap")
        }
        for k in [*KINDS, "fixed", "joint", "ridge"]
    }
    return _summary(
        out,
        "evaluated",
        "test",
        0,
        available=bundle["available"],
        joint_active=bundle["active"],
        test=table.summary(),
        methods=compact,
        scoring="blind selected candidate; see native jobs for physical real-time scores",
    )


def run(out, kind, seed, parents, models=()):
    """One isolated job. No test table read in train/selection jobs."""
    out = Path(out)
    torch.set_num_threads(1)
    check(out.is_dir() and out.name == _job(kind, seed), "P09 learning job identity")
    if kind in KINDS:
        check(seed in SEEDS and not models, "training registry")
    else:
        check(seed == 0 and kind in ("select", "test"), "evaluation registry")
    parents = list(map(Path, parents))
    phases = ("test",) if kind == "test" else ("dev", "cal")
    allowed = {f"P04-dev-P9-native-{phase}-{i}" for phase in phases for i in PHASES[phase]}
    check({p.name for p in parents} == allowed and len(parents) == len(allowed), "cohort isolation")
    data, seals = load_tables(parents, phases)
    if kind == "select":
        return _freeze(out, data, seals, models)
    if kind == "test":
        return _test(out, data["test"], parents, seals, models)
    return _fit(out, kind, seed, data, seals)
