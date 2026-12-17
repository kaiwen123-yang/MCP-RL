"""Evidence reports are separate CPU jobs with no new physical observations."""

from collections import Counter

from p07.common import W, check, put, read, sha
from p08.v3_barrier import verify_publication

from . import plan


def run(out, row):
    jobs, stamp = plan.load()
    paths = [W / k / "result.json" for k in row["needs"]]
    if row["kind"] == "report":
        group = row["args"][0]
        if group == "control":
            from .control import summarize

            result = summarize(paths)
        else:
            from .eval import summarize

            score = [p for p in paths if jobs[p.parent.name]["kind"] == group]
            result = summarize(score)
            if group == "eval":
                from .train_summary import summarize as training

                put(out / "training_summary.json", training(W))
        put(out / (group + ".json"), result)
        return {
            "status": "analyzed",
            "cohort": group,
            "artifacts": {f.name: sha(f) for f in out.iterdir() if f.is_file()},
        }
    check(row["kind"] == "summary" and len(paths) == len(jobs) - 1, "final coverage")
    proofs = {}
    studies = {}
    counts = Counter()
    experiments = Counter()
    actors = 0
    issues = {}
    solver = []
    for path in paths:
        k = path.parent.name
        tag = jobs[k]["kind"]
        rec = read(plan.D / "accepted" / (k + ".json"))
        z = read(path)
        check(
            not z["blocked"]
            and z["registry"] == stamp
            and z["source"] == rec["source"]
            and rec["result"] == sha(path),
            "input changed",
        )
        ids = verify_publication(k, rec["source"], rec["lease"])
        proofs[k] = dict(rec, assets=ids)
        counts[tag] += 1
        experiments[tag] += z["physical"]
        if tag == "report":
            studies[z["cohort"]] = {"job": k, "files": z["artifacts"]}
            for f, h in z["artifacts"].items():
                check(sha(path.parent / f) == h, "report drift")
        if tag == "fit":
            actors += z["actors"]
        if tag == "numerics" and z["status"] != "qualified":
            issues[k] = "fallback path"
        if tag == "control" and z.get("mismatch"):
            issues[k] = z["mismatch"]
        if tag in ("qp", "shadow"):
            solver.append(z)
    check(actors == 96 and set(studies) == {"control", "eval", "cross"}, "study completeness")
    put(out / "receipts.json", proofs)
    put(out / "solver_diagnostics.json", solver)
    return {
        "status": "inspect" if issues else "complete",
        "verified": len(proofs),
        "issues": issues,
        "jobs": dict(counts),
        "positions_by_line": dict(experiments),
        "registered": sum(j["positions"] for j in jobs.values()),
        "actors": actors,
        "reports": studies,
        "scope": "P10 simulation only. Offline replay and QP timing never count as live controls.",
    }
