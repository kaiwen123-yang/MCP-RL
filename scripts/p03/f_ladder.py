"""P03-dev-F01. Continue only the *original* portB and biasguard qualifications.

Run once per series from the new frozen tree. Each native evaluation executes
in its own checkout of its exact E60 revision. No writes to a P02 checkout.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
BASE = Path("/root/autodl-tmp")
POOL = BASE / "MCP-RL-w61-joint/work/w61/pool"
ID = "P03-dev-F01"
FROZEN = {
    "portB": ("49325d09fc6782f2f68604c185abf3e5404aa448",
              "a83365a5904edac537767b8a249749e5fedf31556d559ad014e30b611874c70a",
              "46cf2c1390d30773c6b1d177c5dd41d3af19ab84bb770689204b330b92535287"),
    "biasguard": ("56b10016f8dea8b69089d3e45cb63dc879e01aaf",
                  "5b8f0ed2ee6b400596a316055f6d97f89e5b44468a2e2803f7649066ffc97737",
                  "f40a98eef5cb0d82ab2084fba082095d8ee327001d8cfa93956697b9da7b4cf9"),
}


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, data):
    tmp = p.with_suffix(".tmp-" + str(os.getpid()))
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def git(repo, *args):
    return sp.check_output(["git", "-C", str(repo), *args], text=True).strip()


def original(series):
    rev, receipt, index = FROZEN[series]
    src = BASE / ("MCP-RL-p02x-" + rev[:12])
    require(git(src, "rev-parse", "HEAD") == rev, "predecessor revision")
    job = src / "work/w63/jobs" / ("p02x-" + series + "-e60")
    require(sha(job/"receipt.json") == receipt, "E60 receipt drift")
    r = read(job/"receipt.json")
    ep = Path(r["native_result"]).parent
    require(sha(ep/"index.json") == index, "E60 episode lineage changed")
    c = read(job/"execution-contract.json")
    require(sha(job/"execution-contract.json") == r["contract_sha256"] and
            c["resources"]["torch_device"] == "cpu", "E60 contract")
    idx = read(ep/"index.json")
    require(len(idx["attempts"]) == 2, "unexpected issued episode")
    for stage, a in zip(("E30", "E60"), idx["attempts"], strict=True):
        z = read(src / ("work/p02x/L7_" + series + "_" + stage + ".json"))
        require(z["source"] == rev and z["passed"] and z["build"] == r["build"] and
                z["case_key"] == r["case_key"] == a["case_key"] and a["qualification_usable"] and
                a["stage_status"] == "passed" and a["evaluation_stage"]["level"] == stage and
                z["physics_steps"] == int(stage[1:])*5000 and
                z["native_sha256"] == sha(ep/(a["attempt"]+".json")) and
                read(ep/(a["attempt"]+"-resolved.json"))["workers"] == 1, "invalid " + stage)
    require(z["completed_round_trips"] == 1 and r["passed"] and
            z["native_sha256"] == r["native_sha256"], "E60 incompletion")
    require(all(sha(src/k) == v for k,v in c["w57_execution_sources"].items()), "source drift")
    return src, r, c, ep, idx


def runtime(series):
    return BASE / ("MCP-RL-p03-f01-" + series + "-" + FROZEN[series][0][:12])


def initialize(series, src, r, c, ep, idx):
    dest = runtime(series)
    rev = FROZEN[series][0]
    if not dest.exists():
        # Use only the local object store, no fetch, remote hooks, or copied assets.
        git(BASE, "clone", "--shared", "--no-checkout", "--no-tags", str(src), str(dest))
        git(dest, "sparse-checkout", "init", "--cone")
        git(dest, "sparse-checkout", "set", "scripts", "src", "experiments", "configs", "artifacts")
        git(dest, "checkout", "--detach", rev)
        for name in ("envs/d57", "assets/B_random1000--ideal-potentials.npz", "w56-r60/columns.so",
                     "w57-m/material.so", "r11-frozen/S5-r41", "terrain-memory", "upstreams/mujoco_mpc"):
            path = dest/"work"/name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.symlink_to((src/"work"/name).resolve(strict=True))
        prior = dest/"work/w63/jobs"/r["job"]
        prior.mkdir(exist_ok=False, parents=True)
        (prior/"receipt.json").symlink_to(src/"work/w63/jobs"/r["job"]/"receipt.json")
        records = dest / ep.relative_to(src)
        records.mkdir(exist_ok=False, parents=True)
        for a in idx["attempts"]:
            for suffix in (".json", "-resolved.json"):
                name = a["attempt"] + suffix
                (records/name).symlink_to(ep/name)
        save(records/"index.json", idx)
    require(git(dest, "rev-parse", "HEAD") == rev and
            not git(dest, "status", "--porcelain", "--untracked-files=no") and
            all(sha(dest/k) == v for k,v in c["w57_execution_sources"].items()), "worker source drift")
    return dest


def name(series, stage):
    return f"{ID}-{series}-{stage}"


def worker(series, stage):
    dest = runtime(series)
    require(Path.cwd() == dest and os.environ.get("W61_SLOTS"), "unleased worker")
    src, r, c, ep, idx = original(series)
    initialize(series, src, r, c, ep, idx)
    sys.path[:0] = [str(dest/"scripts"), str(dest/"scripts/w63/next"), str(dest/"scripts/p02x")]
    from w63 import cd_qualify as native
    require(native.ROOT == dest, "module drift")
    native.BACKEND = "scripts/p02x/intervene.py"
    native.job_id = lambda m, d, a, s: r["job"] if s == "E60" else name(series, s)
    os.environ["P02_VARIANT"] = series
    load = native.read

    def inputs(p):
        v = load(p)
        if Path(p).name == "execution-contract.json" and "w57_execution_sources" in v:
            require(sha(p) == c["w63"]["source_W59_contract_sha256"], "W59 identity")
            v["w57_execution_sources"] = c["w57_execution_sources"]
            v["resources"]["torch_device"] = "cpu"
        return v

    native.read = inputs
    job = name(series, stage)
    folder = native.JOBS/job
    folder.mkdir(parents=True, exist_ok=False)
    save(folder/"dispatch.json", dict(job=job, driver=sha(HERE), variant=series,
         slots=os.environ["W61_SLOTS"], affinity=sorted(os.sched_getaffinity(0)), pid=os.getpid(),
         stage=stage, source=FROZEN[series][0], deadline=None, wall_deadline_enabled=False,
         kill_on_conversation_end=False))
    native.run(r["method"], r["disturbance"], r["case"], stage)


def evidence(series, stage, dest, r, c):
    job = name(series, stage)
    folder = dest/"work/w63/jobs"/job
    receipt = folder/"receipt.json"
    x = read(receipt)
    doc = read(x["native_result"])
    execution = read(folder/"execution-contract.json")
    ticket = POOL/"jobs"/(job+".json")
    w = read(ticket)
    require(w["state"] == "ended" and w["exit_code"] == 0 and w["runtime"] == str(dest) and
            w["command"] == [sys.executable, "-B", "-u", str(HERE), series, "--worker", stage] and
            read(folder/"dispatch.json")["driver"] == sha(HERE), "lease binding")
    require(x["case_key"] == r["case_key"] == doc["case_key"] and x["build"] == r["build"] and
            x["stage"] == stage and x["job"] == job and x["physics_steps"] > 0 and
            sha(x["native_result"]) == x["native_sha256"] and
            sha(folder/"execution-contract.json") == x["contract_sha256"] and
            execution["w57_execution_sources"] == c["w57_execution_sources"] and
            execution["resources"] == c["resources"] and execution["w63"] == c["w63"], "case drift")
    trips = doc.get("completed_round_trips", 0)
    passed = (x["passed"] and doc["stage_status"] == "passed" and
              x["physics_steps"] == int(stage[1:])*5000 and trips >= int(stage[1:])//60)
    return dict(native=x, receipt=str(receipt), receipt_sha256=sha(receipt),
                lease=str(ticket), lease_sha256=sha(ticket), completed_round_trips=trips,
                passed=bool(passed))


def drive(series, out, status):
    src, r, c, ep, idx = original(series)
    dest = initialize(series, src, r, c, ep, idx)
    status.update(runtime=str(dest), controller_source=FROZEN[series][0], E60=r)
    env = dict(os.environ, CODEX_HOOK="0", CUDA_VISIBLE_DEVICES="", W61_POOL=str(POOL),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(str(dest/k) for k in
                   ("scripts", "src", "work/upstreams/mujoco_mpc/python")))
    for stage in ("E300", "E600"):
        job = name(series, stage)
        ticket = POOL/"jobs"/(job+".json")
        active = out/(stage+".issued.json")
        if not active.exists():
            suffix = idx["run_id"] + "-" + stage.lower()
            require(not any(BASE.glob("MCP-RL*/work/w63/d-original/*/episodes/"+suffix+"*.json"))
                    and not any(BASE.glob("MCP-RL*/work/w63/d-original/*/raw/"+suffix))
                    and not any(BASE.glob("MCP-RL*/work/w63/jobs/*"+series+"*"+stage.lower()))
                    and not any((POOL/"jobs").glob("*"+series+"*"+stage+"*.json"))
                    and not ticket.exists(), "previous issue found")
            command = [sys.executable, "-B", str(ROOT/"scripts/w61/lease.py"),
                       "--runtime", str(dest), "--job", job, "--slots", "1", "--cores", "1",
                       "--ram-gib", "6", "--gpu-mib", "0", "--scratch-gib", "28", "--",
                       sys.executable, "-B", "-u", str(HERE), series, "--worker", stage]
            save(active, dict(job=job, command=command, time=time.time(), driver=sha(HERE)))
            status.update(state="issued", job=job, lease=str(ticket),
                          receipt=str(dest/"work/w63/jobs"/job/"receipt.json"))
            save(out/"status.json", status)
            with (out/(stage+".log")).open("xb") as log:
                sp.run(command, env=env, cwd=dest, stdout=log, stderr=sp.STDOUT, check=True)
        record = evidence(series, stage, dest, r, c)
        save(out/(stage+".json"), record)
        status["results"][stage] = record
        if not record["passed"]:
            status.update(state="negative", blocked=["E600"] if stage == "E300" else [])
            return
    status.update(state="complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("series", choices=FROZEN)
    parser.add_argument("--worker", choices=("E300", "E600"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(original(args.series)[1]))
        return
    require(os.environ.get("CODEX_HOOK") == "0", "remote hook must be disabled")
    if args.worker:
        return worker(args.series, args.worker)
    require(os.environ.get("TMUX") and ROOT.parent == BASE, "run only on D57 in tmux")
    out = ROOT/"work/p03/F01"/args.series
    out.mkdir(parents=True, exist_ok=True)
    with (out/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(id=ID, series=args.series, driver=sha(HERE), source=git(ROOT,"rev-parse","HEAD"),
                      pid=os.getpid(), results={}, started=time.time(), deadline=None)
        try:
            drive(args.series, out, status)
        except Exception as exc:
            status.update(state="reconcile", error=repr(exc))
            raise
        finally:
            status.update(updated=time.time())
            save(out/"status.json", status)
            print(json.dumps(status))


if __name__ == "__main__":
    main()
