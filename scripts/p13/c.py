"""One nominal solve as both baseline and fallback, with an independently checked feedback alternative."""

import sys, os, json
from unittest.mock import patch
from p07.common import W, ROOT, check, sha, read, put
from p09.reward import scoped
from p12 import c as prior
from . import common as lib

LABEL = "P13C"
D = W / LABEL
PREFIX = "P04-dev-PX13C-"
REG = ROOT / "experiments/terrain_memory/p13/c.json"
GPU = False
LAUNCHER = "scripts/p13/issue.sh"
ARMS = ("parallel", "blocked_return", "previous", "replan")
PHASES = {"dev": range(2688, 2704), "confirm": range(2752, 2800)}
GATE = PREFIX + "report-dev"
SEED = 131218


def job(i, phase):
    return PREFIX + f"control-{phase}-{i}"


def config(i, phase, width):
    s = scoped(prior.config, PHASES=PHASES, SEED=SEED, job=job, ARMS=ARMS, PREFIX=PREFIX, LABEL=LABEL)(
        i, phase, width
    )
    s["domain"]["source_group"] = f"P13C-{phase}-{i}"
    s.update(wbc="P13 nominal reuse, paired suppression, P12 dense, P12 replan")
    return s


def build():
    rows = {}
    for ph, ids in PHASES.items():
        group = []
        for i in ids:
            needs = [] if ph == "dev" else [GATE]
            group.append(lib.add(rows, job(i, ph), "control", [i, ph, 2], [2, 7, 0, 3], 8, needs))
        lib.add(rows, PREFIX + "report-" + ph, "report", [ph], [1, 4, 0, 1], needs=group)
    return dict(
        rows=rows,
        seed=SEED,
        arms=ARMS,
        deadline=None,
        increment_ms=20,
        return_age_ms=40,
        rule="Require equivalent nominal prefix, new soft interventions and noninferior observed success before expansion",
    )


def load():
    return lib.register(REG, build)


def binding():
    p = lib.C12 / "P12C/complete.json"
    v = read(p)
    check(
        v["published"] == 66 and v["phase"] == "complete" and v["source"].startswith("c449e89393ea"),
        "P12C",
    )
    return dict(prior=sha(p))


def verify(x):
    check(x["prior"] == binding()["prior"], "P12C seal")


def group(r):
    return r["kind"]


def priority(r):
    return (r["kind"] != "report", r["args"][0])


def before_admission(rows, tasks):
    lib.decide(rows, tasks, GATE, lambda r: "confirm" in r["args"])
    global ROOM
    ROOM = lib.resource_room(LABEL, 4)


def admit(r, active, tasks, rows):
    if r["kind"] == "report":
        return len(active) == 0
    if not lib.done(lib.M12, "P12M") and r["args"][0] not in (2688, 2689):
        return False
    return len(active) < 2 and 2 * (len(active) + 1) <= ROOM


def permitted(soft, all_, matched, changed):
    # A pass only buys an independent experiment. No success claim at this point.
    return bool(
        soft["parallel"]["cards_with_changed_port"] >= 4
        and changed > 0
        and matched >= 0.90 * changed
        and all_["parallel"]["success"] >= all_["blocked_return"]["success"]
        and all_["parallel_minus_blocked_return"]["all"]["score"].get("mean", -1) >= -0.002
    )


def summary(out, ph):
    from p11.report import delta
    from p09.native_plan import CARDS

    scoped(prior.summarize, ARMS=ARMS, PHASES=PHASES, job=job)(out, ph)
    effects = read(out / "effects.json")
    for name in ("all", "rigid", "soft"):
        keep = [
            read(W / job(i, ph) / "control.json")
            for i in PHASES[ph]
            if name == "all" or (i % 2 == 1) == (name == "soft")
        ]
        pairs = [
            [(d["rows"].get(k + "-previous"), d["rows"].get(k + "-parallel")) for k in CARDS]
            for d in keep
        ]
        effects[name].pop("parallel_minus_serial", None)
        effects[name]["versus_previous"] = delta(pairs)
    a = effects["all"]
    changes = a["parallel"]["cards_with_changed_port"]
    matches = a["parallel_minus_blocked_return"]["matched_prefix_diagnostic_only"]["success"][
        "paired_cards"
    ]
    advance = ph == "dev" and permitted(effects["soft"], a, matches, changes)
    put(out / "effects.json", effects)
    return dict(
        status="analyzed",
        phase=ph,
        matched=matches,
        changes=changes,
        proceed=advance,
        decision="confirm"
        if advance
        else ("insufficient soft, prefix or utility evidence" if ph == "dev" else "finished"),
        effects=sha(out / "effects.json"),
    )


def run(out, r, rev):
    if r["kind"] == "report":
        return summary(out, *r["args"])
    from p04 import xdr_world

    xdr_world.load_modules()
    from p11 import parallel, control, lanes
    from p12.dense import Dense, audit

    class Reuse(Dense):
        def init_returns(self, arm):
            super().init_returns(arm)
            self.enabled = arm != "replan"
            self.reuse_nominal = arm in ("parallel", "blocked_return")

    def measure(path, row, width):
        result = audit(path, row, width, senders=("parallel", "blocked_return", "previous"))
        for line in (path / "p9-feedback.jsonl").read_text().splitlines():
            e = json.loads(line)
            reuse = row["arm"] in ("parallel", "blocked_return")
            check(e["nominal_reused"] == reuse, "wrong nominal mode")
            if reuse:
                check(not e["initial"]["columns"], "modified reference")
                if e["selected"] != 2 and e["initial"]["ok"] and e["applied"]:
                    check(e["initial"]["mapped"] == e["mapped"], "unrequested nominal change")
        return result

    check(lanes.HINT and os.environ["P11_WAKE"] == "1", "helper identity")
    with patch.object(parallel, "Parallel", Reuse):
        return scoped(control.run, config=config, measure=measure)(out, *r["args"])


if __name__ == "__main__":
    print(lib.register(REG, build, sys.argv[1:] == ["--write"])[1])
