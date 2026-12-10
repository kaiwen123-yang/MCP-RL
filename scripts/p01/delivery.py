"""Publish one closed P01 simulation from D57. Never starts physics or removes an original."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import uuid
import tarfile
import time

from w63 import delivery as volumes
from w63.next import reconcile as remote

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / "work/w63/jobs"
OUT = ROOT / "work/p01/delivery"
read, save, sha = remote.read, remote.save, remote.sha
SECRET = re.compile(
    rb"(?i)github_pat_|gh[pousr]_[A-Za-z0-9]{8,}|-----BEGIN [^\n]{0,32}PRIVATE KEY|"
    rb"authorization\s*:\s*(basic|bearer)|(?:password|access_token|api_key|gh_token|github_token)"
    rb"""[ "'\t]*[:=][ "'\t]*[A-Za-z0-9_+/.=-]{6,}|https?://[^/\s]{1,120}:[^/\s]{1,120}@|"""
    rb"(?:sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})")
PUBLIC = {".json", ".jsonl", ".log", ".csv", ".xml", ".npz", ".mp4", ".bin", ".mjb"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def inventory(folder, scan=True):
    """Freeze exactly the W63 candidate files before the first POST. No external run links."""
    check(folder.is_dir() and folder.resolve() == folder, "missing job or linked root")
    check(not (folder / "source.json").exists(), "external records unsupported")
    index, excluded = hashlib.sha256(), 0
    for f in sorted(folder.rglob("*")):
        check(not f.is_symlink() and f.resolve().is_relative_to(folder.resolve()), "linked content")
        if f.is_dir():
            continue
        check(f.is_file() and f.stat().st_nlink == 1, "special file or hardlink")
        name = f.relative_to(folder).as_posix()
        if f.suffix.lower() not in PUBLIC:
            excluded += 1  # e.g. technical traceback .txt stays local under W63 rules
            continue
        check(not SECRET.search(name.encode()) and not any(s.startswith(".") for s in f.relative_to(folder).parts),
              "unsafe member name")
        h, tail = hashlib.sha256(), b""
        with f.open("rb") as stream:
            while data := stream.read(2**20):
                h.update(data)
                if scan and f.suffix.lower() in {".json", ".jsonl", ".log", ".csv", ".xml"}:
                    check(not SECRET.search(tail + data), "credential marker in text")
                    tail = data[-512:]
        index.update(name.encode() + b"\0" + h.digest())
    return {"sha256": index.hexdigest(), "excluded": excluded}


def branches(folder, receipt):
    good, missing = {}, []
    for b in receipt["branches"]:
        h, k = b["history"], b["mode"]
        check(h in ("loaded", "fresh") and type(k) is int and k in (0, 1, 3), "branch identity")
        label = f"{h}-{k}"
        check(label not in good and label not in missing, "duplicate branch")
        if b.get("exit_status") == "technical_interruption":
            missing.append(label)
            continue
        check(b["exit_status"] == "physical_result", "unknown branch status")
        check(sha(folder / label / "result.json") == b["result_sha256"], "result digest")
        check(sha(folder / "split.json") == b["split_sha256"], "fork digest")
        for sub in ("support", "common", label):
            check((folder / sub / "trajectory.npz").is_file(), "missing sealed physical trajectory")
        good[label] = b
    return good, missing


def render_child(job):
    # Restrict W63's branch iterator to sealed physical results. Its sha() still binds
    # the complete original receipt including every technical failure.
    from w63.repair import evidence
    folder = JOBS / job
    r = read(folder / "receipt.json")
    good, missing = branches(folder, r)
    check(good and os.getenv("W61_SLOTS"), "render requires a lease")
    name = "video-" + job
    dest = JOBS / name
    with (OUT / (job + ".render.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest / "receipt.json").is_file():
            return
        # W63 ffmpeg uses -y. Stage incomplete output outside the published directory,
        # never replace a previous movie, and make the entire confirmed set visible at once.
        stage = OUT / (job + ".render")
        stage.mkdir(exist_ok=True)
        if not (stage / job).exists():
            (stage / job).symlink_to(folder, target_is_directory=True)
        check((stage / job).resolve() == folder, "staging parent")
        if (stage / name).exists():
            (stage / name).rename(stage / ("partial-" + uuid.uuid4().hex))
        evidence.NEW = stage
        original = evidence.read
        evidence.read = lambda p: dict(r, branches=list(good.values())) if p == stage / job / "receipt.json" else original(p)
        evidence.render(job)
        record = stage / name / "receipt.json"
        data = read(record)
        check(not data["missing"], "renderer omitted a sealed branch")
        for movie in data["movies"]:
            for key in ("path", "pts_file"):
                movie[key] = str(dest / Path(movie[key]).name)
        save(record, dict(data, missing=missing, source_commit=r["source_commit"]))
        (stage / name).rename(dest)


def render(job):
    from w61.lease import POOL
    check((POOL / "capacity.json").is_file(), "W61 pool unavailable")
    check(shutil.which("ffprobe") and shutil.which("nvidia-smi"), "missing ffprobe or nvidia-smi")
    check(all(importlib.util.find_spec(x) for x in ("mujoco", "PIL", "numpy")), "missing renderer imports")
    check("h264_nvenc" in sp.check_output(["/usr/bin/ffmpeg", "-hide_banner", "-encoders"], text=True), "NVENC")
    # W61 memoizes even failed leases. Each media-only retry needs its own lease ID.
    cmd = [sys.executable, "-B", "scripts/w61/lease.py", "--runtime", str(ROOT), "--job",
           "w63-render-" + job + "-" + uuid.uuid4().hex[:12], "--slots", "1", "--cores", "1.5",
           "--ram-gib", "4", "--gpu-mib", "1800", "--scratch-gib", "1", "--",
           sys.executable, "-B", "-u", "-m", "p01.delivery", job, "--render-child"]
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / s) for s in ("scripts", "src", "work/upstreams/mujoco_mpc/python")] +
                                       [env.get("PYTHONPATH", "")])
    with (OUT / (job + ".render.log")).open("ab") as log:
        sp.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=sp.STDOUT, check=True)


def media(folder, video, good, missing):
    import numpy as np
    r = read(video / "receipt.json")
    check(r["parent"] == folder.name and r["parent_sha256"] == sha(folder / "receipt.json"), "video parent")
    check(r["physics_steps"] == 0 and r["missing"] == missing, "video denominator")
    proof = {}
    for m in r["movies"]:
        k = f"{m['history']}-{m['mode']}"
        check(k in good and k not in proof and good[k]["result_sha256"] == m["source_sha256"], "movie identity")
        paths = [folder / piece / "trajectory.npz" for piece in ("support", "common", k)]
        check([sha(p) for p in paths] == m["trace_hashes"], "rendered traces")
        f, side = video / (k + ".mp4"), video / (k + ".pts.npz")
        check(Path(m["path"]) == f and Path(m["pts_file"]) == side and sha(f) == m["sha256"], "movie hash")
        n = m["frame_count"]
        clocks = []
        for p in paths:
            with np.load(p, allow_pickle=False) as trace:
                clocks.append(trace["control"][:, 0].copy())
        clock = np.concatenate(clocks)
        with np.load(side, allow_pickle=False) as z:
            t, pts, rows = (z[key] for key in ("physical_s", "ffprobe_pts_s", "trajectory_row"))
            check(len(t) == len(pts) == len(rows) == n > 0 and rows[0] == 0 and rows[-1] == len(clock)-1
                  and np.all(np.diff(rows) >= 0) and np.max(abs(clock[rows] - t)) < 1e-6
                  and np.max(abs(pts - np.arange(n)/30)) < 1e-6, "movie timebase")
        proof[k] = dict(frames=n, sha256=m["sha256"], pts_sha256=sha(side))
    check(proof.keys() == good.keys(), "incomplete video set")
    expected = {"receipt.json"} | {k + ext for k in proof for ext in (".mp4", ".pts.npz")}
    check({f.name for f in video.iterdir()} == expected, "unexpected movie member")
    return proof


def release(tag, src):
    # Only a confirmed 404 can initiate creation. Lost responses reconcile on retry.
    key = "releases/tags/" + tag
    try:
        rel = json.loads(volumes.gh("api", "repos/" + remote.REPO + "/" + key))
    except RuntimeError as err:
        if "HTTP 404" not in str(err):
            raise
        check(remote.api("commits/" + src)["sha"] == src, "source not pushed")
        volumes.gh("release", "create", tag, "--repo", remote.REPO, "--target", src,
                   "--latest=false", "--title", "P01 development simulations " + src[:12],
                   "--notes", "Paired simulation originals and trajectory renders. See W63-members.json per volume.")
        rel = remote.api(key)
    check(rel["tag_name"] == tag and remote.api("commits/" + tag)["sha"] == src, "release source")
    return rel


def recoverable(job, source, assets):
    """Bind the actual uploaded TAR hashes to complete source extents, without downloading originals."""
    indices = {a["name"]:a for a in assets}
    folder = JOBS/job
    members = [(p,"job/"+p.relative_to(folder).as_posix()) for p in sorted(folder.rglob("*"))
               if p.is_file() and p.suffix.lower() in PUBLIC]
    members.sort(key=lambda item:item[1])
    covered = {}
    for i,part in enumerate(volumes.volumes(members),1):
        name = f"{job}-{source[:12]}-p{i:04d}.tar"
        asset = indices.pop(name)
        check(asset["source_commit"]==source, "different release source")
        # Re-stream the deterministic archive to the data disk. Only one scratch volume exists at a time.
        import tempfile
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            path = Path(tmp)/name
            volumes.tarball(path,part,source,job)
            check(path.stat().st_size==asset["size"] and "sha256:"+sha(path)==asset["digest"],"restoration hash")
            with tarfile.open(path) as tar:
                manifest = json.load(tar.extractfile("W63-members.json"))
                check(manifest["source_commit"]==source and manifest["job"]==job,"manifest source")
                for (local,arc,start,n,total), m in zip(part,manifest["members"],strict=True):
                    check(m["source"]==arc and m["offset"]==start==covered.get(arc,0)
                          and m["original_bytes"]==total and m["bytes"]==tar.getmember(m["member"]).size==n,
                          "noncontiguous original")
                    with local.open("rb") as src, tar.extractfile(m["member"]) as body:
                        src.seek(start)
                        while block := body.read(2**20):
                            check(block==src.read(len(block)),"restored bytes differ")
                    covered[arc]=start+n
    check(not indices and covered=={name:p.stat().st_size for p,name in members},"incomplete archive")
    return len(covered)


def publish_verified(tree, tag, src, job):
    assets = []
    with (OUT / "publish.lock").open("a") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        check(all(inventory(JOBS / k, scan=False) == v for k, v in tree.items()), "input changed before upload")
        live = release(tag, src)
        for k in tree:
            dest = ROOT / "work/w63/published" / k
            for part in dest.glob("*.release.json"):
                check(read(part) == dict(id=live["id"], tag_name=tag), "stale volume plan")
            assets.extend(remote.upload(ROOT, k, src, live))
        verified = remote.api("releases/tags/" + tag)
        remote.prove(assets, verified)
        check(all(inventory(JOBS / k, scan=False) == v for k, v in tree.items()), "input changed during upload")
    return assets, verified


def deliver(job, offline=False):
    folder, video = JOBS / job, JOBS / ("video-" + job)
    tree = {job: inventory(folder)}
    r = read(folder / "receipt.json")
    src, digest = r["source_commit"], sha(folder / "receipt.json")
    check(r["job"] == job and r.get("finished") and r.get("status"), "job is not closed")
    check(re.fullmatch("[a-f0-9]{40}", src) and src == sp.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "run from the source worktree")
    good, missing = branches(folder, r)
    if offline:
        return dict(ok=True, job=job, offline=True, renderable=list(good), missing=missing, inputs=tree)
    check(__debug__ and shutil.which("gh") and os.getenv("GH_HOST", "github.com") == "github.com", "gh or Python flags")
    # The W62 virtualenv wrapper writes its own ledger. Use the official CLI directly on the same egress.
    check(os.environ.get("W62_EFFECTIVE_EGRESS")=="autodl-academic","official egress")
    volumes.GH = "/usr/local/bin/gh"
    proof = {}
    if good:
        check(not video.is_symlink(), "linked video root")
        if not (video / "receipt.json").is_file():
            render(job)
        tree[video.name] = inventory(video)
        proof = media(folder, video, good, missing)
    tag = "p01-dev-" + src[:12]
    # Acknowledgements survive lost connections. Never reuse them with changed files.
    seal = OUT / (job + ".inputs.json")
    if seal.exists():
        check(read(seal) == tree, "closed files changed after sealing")
    else:
        check(not any((ROOT / "work/w63/published" / k).exists() for k in tree), "unbound previous publication")
        save(seal, tree)
    # A lost upload response is reconciled by name and digest by the original publisher.
    # Retry only observed network failures. Never repeat physics, rendering or a conflicting POST.
    def get_api(path):
        return json.loads(volumes.gh("api","repos/"+remote.REPO+"/"+path))
    remote.api = get_api
    for attempt in range(3):
        try:
            assets,verified = publish_verified(tree,tag,src,job)
            break
        except RuntimeError as exc:
            transient = ("tls handshake timeout","connection reset by peer","unexpected eof",
                         "http 502","http 503","http 504","i/o timeout","connection timed out")
            if attempt==2 or not any(t in str(exc).lower() for t in transient):
                raise
            time.sleep(5*(attempt+1))
    restored = sum(recoverable(k,src,[a for a in assets if a["name"].startswith(k+"-")]) for k in tree)
    result = dict(ok=True, job=job, source_commit=src, release=verified["html_url"], verified_at=remote.stamp(),
                  bytes=sum(a["size"] for a in assets), assets=assets, receipt_sha256=digest, inputs=tree,
                  reconstruction=dict(files=restored,volumes=len(assets)),media=proof, missing=missing, new_physics_steps=0, new_training_updates=0)
    save(OUT / (job + ".remote.json"), result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--check", action="store_true", help="read the local receipt only, no render or network")
    ap.add_argument("--render-child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    try:
        check(re.fullmatch(r"p01-[A-Za-z0-9_-]{1,140}", a.job), "invalid P01 job")
        if a.check:
            result = deliver(a.job, True)
        elif a.render_child:
            render_child(a.job)
            result = dict(ok=True, job=a.job, rendered=True)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            with (OUT / (a.job + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = deliver(a.job)
    except Exception as err:
        # Upstream exceptions can include authenticated stderr. Do not echo it.
        result = dict(ok=False, job=a.job if re.fullmatch(r"p01-[A-Za-z0-9_-]{1,140}", a.job) else None,
                      error=type(err).__name__, stage=err.__traceback__.tb_lineno)
        if type(err) is ValueError and err.__traceback__.tb_next is not None:
            tb = err.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if tb.tb_frame.f_code is check.__code__:
                result["reason"] = str(err)
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
