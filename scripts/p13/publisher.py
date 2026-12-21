"""Use the original D57 P04 single writer after retirement of the academic proxy."""
import os
import sys
from pathlib import Path
from p04 import delivery
from p07.common import BASE, ROOT, check, read
from p03.official_resume import Conflict, official

tx = delivery.tx


def direct_on_retirement():
    # Match the existing verified, trust_env=False direct transport. Do not
    # reinterpret an error from a data or identity check as a routing error.
    try:
        official()
    except Conflict:
        notice = Path("/etc/network_turbo").read_text(encoding="utf-8")
        check("AutoDL" in notice and "停止维护学术加速" in notice, "unrecognized provider change")
        tx.save(delivery.D / "route.json", dict(at=tx.now(), route="direct", reason="academic_retired"))
        return None
    return pick_original()


pick_original = tx.pick


def main():
    check(ROOT.parent == BASE and Path.cwd() == ROOT and os.getenv("CODEX_HOOK") == "0", "D57 scope")
    if sys.argv[1:] == ["--check"]:
        proof = read(delivery.D / "complete/P04-dev-PX13L1-eval-0-0-1024-now.json")["assets"][0]
        check(proof["id"] == 913913601, "wrong prior file")
        c = tx.Client(direct_on_retirement())
        row = c.call("releases/assets/" + str(proof["id"]))
        tx.bind(row, proof["name"], proof["size"], proof["sha256"])
        print("verified", row["id"], c.route, flush=True)
        return
    check(not sys.argv[1:] and os.getenv("TMUX"), "single writer session")
    tx.pick = direct_on_retirement
    delivery.main()


if __name__ == "__main__":
    main()
