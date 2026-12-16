"""Independent low-priority P09 output recycling, never a second uploader."""

import fcntl
import os
import shutil
import time
import traceback

from p07.common import POOL, W, check, now, put, read, sha
from p08.v3_barrier import verify_publication

from p09 import barrier, plan
from p09.storage import dispose


def main():
    check(os.getenv("TMUX") and os.getenv("CUDA_VISIBLE_DEVICES") == "", "passive CPU process")
    rev = barrier.frozen()
    rows, stamp = plan.load()
    D = plan.D
    with (POOL.parent / "p09-reclaim.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (D / "barrier.json").exists() or not (D / "status.json").exists():
            time.sleep(45)
        barrier.check_seal(rev)
        store = D / "retired"
        store.mkdir(exist_ok=True)
        done = {}
        errors = {}
        while True:
            state = read(D / "status.json")
            check(state["source"] == rev and state["registry"] == stamp, "wrong controller")
            for k, t in state["tasks"].items():
                if k in done or k in errors or rows[k]["kind"] not in ("native", "s7", "eval"):
                    continue
                if t["stage"] != "done" or not t.get("assets"):
                    continue
                try:
                    check(
                        read(D / "accepted" / (k + ".json"))["result"]
                        == t["result"]
                        == sha(W / k / "result.json")
                        and t["lease"] == sha(POOL / (k + ".json"))
                        and verify_publication(k, rev, t["lease"]) == t["assets"],
                        "different evidence",
                    )
                    receipt = dispose(store, k, None, apply=True, own=rev)
                    done[k] = receipt["size"]
                    print(now(), k, done[k], sum(done.values()), flush=True)
                except Exception:  # noqa: BLE001 - retain the full error and preserve unverified evidence
                    errors[k] = traceback.format_exc()
                    print(now(), k, errors[k], flush=True)
                put(
                    D / "space.json",
                    {
                        "at": now(),
                        "checked": len(done),
                        "bytes": sum(done.values()),
                        "issues": errors,
                        "free_gib": round(shutil.disk_usage(W).free / 2**30, 2),
                    },
                )
            if state["finished"]:
                put(
                    D / "reclaimed.json",
                    {"at": now(), "bytes": sum(done.values()), "jobs": done, "issues": errors},
                )
                return
            time.sleep(25)


if __name__ == "__main__":
    main()
