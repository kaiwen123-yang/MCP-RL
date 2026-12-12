"""P03-dev-AB01. Run each lane under the existing W61 lease, PYTHONPATH=src:scripts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
ID = "P03-dev-AB01"
P2 = Path("/root/autodl-tmp/MCP-RL-p02x-67a201f1c76a/work/p02x")
P2B = Path("/root/autodl-tmp/MCP-RL-p02x-a6abc1fd87f6/work/p02x")
PROBES = {
    1: "f2c56edae38f497469446eea601c62cb7920bc73565e6f58a3a9aa00009cbff5",
    2: "41c2111c693930993d2909be4b34b30e564aa4dc47c4b0b793f1948f3ccf2520",
    4: "a0b2557a211d6572c07360753d21a34534b50b0cb0a2494102e218b96273f6ee",
}
MPM = "1574ac2bb3d0656a1a8273d155a614be24d2d509c0d144d7ec8308c62578cf5d"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"wrong input digest {path}")
    return json.loads(path.read_bytes())


def probes():
    rows = {k: checked(P2/f"L1I_d2_w6_s{k}.json", v) for k, v in PROBES.items()}
    if any(r["source_sha256"] != MPM for r in rows.values()):
        raise ValueError("L1I solver differs")
    return rows


def put(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2)+"\n")
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lane", choices=["a", "b", "check"])
    cli.add_argument("--out", type=Path)
    cmd = cli.parse_args()
    if not os.getenv("W61_SLOTS") or os.getenv("CODEX_HOOK") != "0":
        raise RuntimeError("require W61 lease and CODEX_HOOK=0")
    dest = (cmd.out or ROOT/"work"/"p03"/ID/cmd.lane).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    run = dict(id=ID, lane=cmd.lane, directory=str(dest), started_unix=time.time(),
               pid=os.getpid(), slots=os.environ["W61_SLOTS"],
               source=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               files={p.name: sha(p) for p in Path(__file__).parent.glob("ab*.py")},
               deadline=None, wall_deadline_enabled=False, kill_on_conversation_end=False,
               M1=False, M2=False, G1=False, calibrated=False, formal_training_allowed=False)
    with (dest/"issued.json").open("x") as f:
        json.dump(run, f, sort_keys=True)

    def update(**progress):
        put(dest/"status.json", {**run, "state":"running", "unix":time.time(), **progress})

    update(stage="inputs", valid=0)
    try:
        if cmd.lane == "b":
            from .ab_b import run_b
            report = run_b(dest, update)
        else:
            from .ab_a import run_a, selfcheck
            report = selfcheck() if cmd.lane == "check" else run_a(dest, update)
        final = dict(run, **report, finished_unix=time.time(), passed=False)
        put(dest/"summary.json", final)
        summary = dict(state="done" if report["ok"] else "issue", valid=report["valid"],
                       summary=str(dest/"summary.json"), sha256=sha(dest/"summary.json"),
                       ok=report["ok"], passed=False)
        update(**summary)
        print(json.dumps(summary), flush=True)
        if not report["ok"]:
            raise SystemExit(2)
    except Exception:
        last = json.loads((dest/"status.json").read_text())
        last.update(state="issue", error=traceback.format_exc(), unix=time.time())
        put(dest/"status.json", last)
        raise


if __name__ == "__main__":
    main()
