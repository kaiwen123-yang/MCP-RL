"""Fit after P12N, freeze validation-only choices, execute once per new test parent."""

import hashlib
import json
import sys
from unittest.mock import patch

from p07.common import BASE, POOL, ROOT, W, check, put, read, sha
from . import n

LABEL = "P12M"
D = W / LABEL
REG = ROOT / "experiments/terrain_memory/p12m/plan.json"
PREFIX = "P04-dev-PX12M-"
SEEDS = tuple(range(9211, 9219))
FAMILIES = ("ppo", "info", "direct", "decomp", "flat", "multi", "single", "nohistory", "noaction", "mlp")
ONLINE = ("fixed", "ppo", "direct", "decomp", "multi", "single", "mlp", "ridge", "blend")
ORIGIN = "0627f10af5b93795aa352f5ef420e0155ffb0380"
N = BASE / ("MCP-RL-p04-" + ORIGIN[:12]) / "work/p04"
GPU = False
LAUNCHER = "scripts/p04/launch.sh"
LOCK = PREFIX + "freeze"


def build():
    rows = {}

    def add(k, kind, args, ram=4, positions=0, needs=()):
        check(k not in rows and all(i in rows for i in needs), "register")
        rows[k] = dict(
            kind=kind,
            args=args,
            cost=[1, ram, 0, 5 if positions else 1],
            positions=positions,
            needs=list(needs),
            cmd=["p12.engine", "worker", k],
        )
        return k

    ready = add(PREFIX + "training-data", "inputs", [])
    fits = [
        add(PREFIX + f"model-{kind}-{seed}", "train", [kind, seed], needs=[ready])
        for seed in SEEDS
        for kind in FAMILIES
    ]
    add(LOCK, "freeze", [], needs=[ready, *fits])
    tt = [
        add(n.job(i, "test", PREFIX), "control", [i, "test"], 7, 2 * (len(n.RAW) + len(ONLINE)), [LOCK])
        for i in n.PHASES["test"]
    ]
    add(PREFIX + "statistics", "report", [], 7, needs=[LOCK, *fits, *tt])
    return dict(
        rows=rows,
        seeds=SEEDS,
        families=FAMILIES,
        online=ONLINE,
        menu=n.MENU,
        origin=ORIGIN,
        deadline=None,
        test_parents=list(n.PHASES["test"]),
        updates=96,
        selection="lower median validation rank within family",
    )


def encode():
    return (json.dumps(build(), sort_keys=True, separators=(",", ":")) + "\n").encode()


def load():
    x = REG.read_bytes()
    check(x == encode(), "P12M registry")
    return json.loads(x)["rows"], hashlib.sha256(x).hexdigest()


def binding():
    s = read(N / "P12N/boundary.json")
    check(
        s["source"] == ORIGIN and s["registry"] == hashlib.sha256(n.encode()).hexdigest(),
        "P12N boundary",
    )
    return dict(upstream=sha(N / "P12N/boundary.json"))


def verify(x):
    check(x["upstream"] == binding()["upstream"], "P12N source")


def group(r):
    return r["args"][0] if r["kind"] == "train" else r["kind"]


def priority(r):
    return r["kind"]


def admit(r, active, tasks, rows):
    if r["kind"] == "control":
        good = sum(
            v["stage"] == "done" and rows[k]["kind"] == "control" and v["status"] == "complete"
            for k, v in tasks.items()
        )
        return len(active) < (8 if good >= 2 else 2)
    return len(active) < 7


def await_inputs(report):
    import time
    from p07.common import now

    while True:
        prior = read(N / "P12N/latest.json")
        check(
            prior.get("source") == ORIGIN and prior["phase"] not in ("inspect", "stopped_on_error"),
            "upstream error",
        )
        if prior["counts"].get("done") == 160:
            check(sha(N / "P12N/boundary.json") == report["upstream"], "wrong producer")
            return
        check(not prior.get("issues") and not prior["counts"].get("blocked"), "upstream gaps")
        put(
            D / "latest.json",
            dict(
                at=now(),
                phase="awaiting_native",
                source=report["source"],
                registry=report["registry"],
                upstream=prior["counts"],
                upstream_at=prior["at"],
                active=[],
                deadline=None,
                wall_deadline_enabled=False,
                kill_on_conversation_end=False,
            ),
        )
        time.sleep(60)


def table(phase):
    from p09 import learn_data as ld

    source, prefix = (W, PREFIX) if phase == "test" else (N, n.PREFIX)
    meta = "P12M" if phase == "test" else "P12N"
    docs = []
    paths = {}
    noise = 0.0
    for i in n.PHASES[phase]:
        k = n.job(i, phase, prefix)
        p = source / k
        cert = read(source / meta / "accepted" / (k + ".json"))
        r = read(p / "result.json")
        check(
            cert["id"] == k
            and cert["lease"] == sha(POOL / (k + ".json"))
            and cert["result"] == sha(p / "result.json")
            and not cert["blocked"]
            and cert["source"] == r["source"]
            and (phase == "test" or cert["source"] == ORIGIN)
            and r["learning_sha256"] == sha(p / "learning.json")
            and r["native_sha256"] == sha(p / "native.json"),
            "unverified parent " + k,
        )
        entry = read(p / "learning.json")
        check(entry["parent"] == i and entry["phase"] == phase, "split contamination")
        paths[k] = r["learning_sha256"]
        cards = {x["card"]: x for x in entry["cards"]}
        check(not cards or set(cards) == set(ld.CARDS), "partial parent")
        with patch.object(ld, "MENU", n.MENU):
            docs.extend(ld._one(i, cards[c]) if cards else ld._empty(i, c) for c in ld.CARDS)
        if cards:
            noise = max(noise, entry["twin_max_abs_score"])
    return ld.Table(docs, noise), paths


def initial(out):
    from p09.learn_eval import constant

    t, files = table("dev")
    check(
        t.valid.sum() >= 32 and t.noise == 0, "insufficient valid development decisions or failed twins"
    )
    put(out / "inputs.json", files)
    return dict(
        status="sealed", evidence=t.summary(), constant=constant(t), digest=sha(out / "inputs.json")
    )


def train(out, kind, seed):
    import torch
    from . import models

    torch.set_num_threads(1)
    t, files = table("dev")
    check(
        files == read(W / (PREFIX + "training-data") / "inputs.json") and models.KINDS == FAMILIES,
        "training split",
    )
    trace = []
    ck = models.train(t, kind, seed, trace.append)
    put(out / "updates.json", trace)
    torch.save(ck, out / "model.pt")
    check(len(trace) == 96 and ck["updates"] == trace[-1]["optimizer_steps"], "fit log")
    loaded = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    models.restore(loaded)
    return dict(
        status="trained",
        family=kind,
        seed=seed,
        model=sha(out / "model.pt"),
        updates=ck["updates"],
        changes=ck["changed"],
        examples=ck["examples"],
        parameters=ck["parameters"],
    )


def weight(kind, seed):
    import torch

    folder = W / (PREFIX + f"model-{kind}-{seed}")
    f = folder / "model.pt"
    check(sha(f) == read(folder / "result.json")["model"], "checkpoint digest")
    return torch.load(f, map_location="cpu", weights_only=True)


def lock(out):
    import torch
    from . import models as z

    torch.set_num_threads(1)
    dev, _ = table("dev")
    cal, files = table("cal")
    check(cal.valid.sum() >= 8 and cal.noise == 0, "calibration set insufficient")
    fixed = z.ev.constant(dev)
    report = {}
    bundle = dict(fixed=fixed, ridge=z.fit.fit_ridge(dev), active=True)
    for k in FAMILIES:
        trials = {}
        for seed in SEEDS:
            trials[seed] = z.evaluate(cal, weight(k, seed), fixed)[0]
        order = sorted(SEEDS, key=lambda s: (trials[s]["success"], trials[s]["mean"], -s))
        selected = order[(len(order) - 1) // 2]
        bundle[k] = weight(k, selected)
        report[k] = dict(selected=selected, by_seed=trials)
    scores = {k: z.ev.summary(cal, z.packet(cal, k, bundle), fixed) for k in ONLINE}
    b = scores["blend"]
    bundle["active"] = bool(
        not b["harm"]
        and b["relative_to_matched_distribution"]["mean"] > 0
        and all(
            b["success"] >= scores[k]["success"] and b["mean"] > scores[k]["mean"]
            for k in ("fixed", "ppo", "decomp", "multi", "mlp", "ridge")
        )
    )
    torch.save(bundle, out / "locked.pt")
    put(
        out / "validation.json",
        dict(validation=scores, selection=report, inputs=files, blend_enabled=bundle["active"]),
    )
    return dict(
        status="frozen",
        active=bundle["active"],
        fixed=fixed,
        bundle=sha(out / "locked.pt"),
        audit=sha(out / "validation.json"),
    )


def locked():
    import torch

    folder = W / LOCK
    check(sha(folder / "locked.pt") == read(folder / "result.json")["bundle"], "frozen weights")
    return torch.load(folder / "locked.pt", weights_only=True, map_location="cpu")


def loader(unused, role):
    from .models import Decision

    check(role in ONLINE, "role")
    actor = Decision(role, locked())
    for i in range(4):
        actor.select([0.0] * 217, n.MENU)
    return actor


def analyze(out):
    import torch
    from . import models as z
    from .stats import online

    torch.set_num_threads(1)
    test, files = table("test")
    bundle = locked()
    fixed = bundle["fixed"]
    by_seed = {k: {s: z.evaluate(test, weight(k, s), fixed)[0] for s in SEEDS} for k in FAMILIES}
    lookup = {k: z.ev.summary(test, z.packet(test, k, bundle), fixed) for k in ONLINE}
    put(out / "lookup.json", dict(lookup=lookup, by_seed=by_seed, inputs=files, coverage=test.summary()))
    panels = [read(W / k / "native.json") for k in files]
    put(out / "online.json", online(panels, ONLINE))
    return dict(
        status="analyzed",
        live=sha(out / "online.json"),
        lookup=sha(out / "lookup.json"),
        active=bundle["active"],
    )


def run(out, r, rev):
    kind = r["kind"]
    if kind == "inputs":
        return initial(out)
    if kind == "train":
        return train(out, *r["args"])
    if kind == "freeze":
        return lock(out)
    if kind == "control":
        return n.simulate(out, *r["args"], ONLINE, PREFIX, loader)
    if kind == "report":
        return analyze(out)
    raise ValueError(kind)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        REG.parent.mkdir(parents=True, exist_ok=True)
        REG.write_bytes(encode())
    print(load()[1])
