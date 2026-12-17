"""Identity and read-only coexistence metadata, no P09/P10 outcome access."""

from p07.common import check, read, sha
from p10.guard import frozen as frozen  # noqa: PLC0414 - worker identity interface

from .plan import P10, P10_ID, REG, D


def seal():
    r = read(P10 / "launch.json")
    check(
        r["source"] == P10_ID
        and r["registry"]
        == sha(P10.parents[2] / "experiments/terrain_memory/p10/plan.json"),
        "P10 identity",
    )
    return {
        "p10_source": P10_ID,
        "p10_boundary": sha(P10 / "boundary.json"),
        "p10_registry": r["registry"],
    }


def check_seal(rev):
    s = read(D / "boundary.json")
    check(
        s["source"] == rev
        and s["registry"] == sha(REG)
        and all(s[k] == v for k, v in seal().items()),
        "P11 identity",
    )
    return s
