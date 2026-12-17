"""Planning scenarios for the saved D57 snapshot only. Never issues or stops work."""

import datetime as dt
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def scenario(snapshot, speed, scale=1.0):
    # One minute increments. Sender is shared. Backlogs are in GiB.
    info = snapshot["queues"]
    origin = dt.datetime.fromisoformat(snapshot["at"])

    def stamp(m):
        return (origin + dt.timedelta(minutes=round(m))).isoformat(timespec="minutes")

    def backlog(k):
        return info[k]["upload_backlog_gib"]

    q9 = backlog("P09")
    q10 = backlog("P10")
    q11 = backlog("P11") + backlog("P11H")
    s9 = []
    wait = []
    for r in snapshot["p09_native_remaining"].values():
        soft = r["stratum"] == "soft"
        sec, size = (190, 1.62) if soft else (58, 1.30)
        n = r["observed"]
        if r["state"] == "new":
            wait.append((42 * sec * scale / 60, size))
        else:
            # Shrink the current mean toward the stratum mean by eight branches.
            rate = ((r["duration"] or 0) + 8 * sec) / (n + 8)
            s9.append((max(1, (42 - n) * rate * scale / 60), size))
    eval_size = snapshot["p09_historical"]["eval"]["mean_gib"]
    remain = info["P10"]["remaining"]
    panels = remain["cross"] + remain["eval"]
    cp10 = remain["control"]
    cp11 = sum(info[k]["remaining"]["control"] for k in ("P11", "P11H"))
    size = (
        q9
        + q10
        + q11
        + sum(s for _, s in s9 + wait)
        + eval_size * panels
        + 0.53 * cp10
        + 0.245 * cp11
        + 0.06 * remain["fit"]
    )
    # Three concurrent streams. Include a modest allowance for checkpoint writes.
    active = snapshot["gpu"].values()
    sec = max(x["seconds_per_update_recent60"] for x in active)
    first = max(512 - x["min"] for x in active)
    training = (first + 512 * (remain["fit"] - len(active)) / 3) * sec / 60 * scale + 12
    finished = {}
    for m in range(7 * 24 * 60):
        q9 += sum(s for t, s in s9 if t <= 1)
        s9 = [(t - 1, s) for t, s in s9 if t > 1]
        while wait and len(s9) < 16 and q9 < 65:
            s9.append(wait.pop(0))
        if not wait and not s9:
            finished.setdefault("p09_native", stamp(m))
            if q9 <= 1e-9:
                finished.setdefault("p09_delivery", stamp(m))
        prior_done = "p09_delivery" in finished
        if m < training:
            q10 += 0.06 * remain["fit"] / training
        else:
            finished.setdefault("training", stamp(m))

        def advance(left, concurrency, minutes):
            return min(left, concurrency / (scale * minutes))

        # Shared CPU capacity. Avoid assuming both new queues can fill all slots during P09.
        if q9 < 35 and q10 < 42:
            cap = 1 if len(s9) >= 12 else 2 if not prior_done else 4
            done = advance(cp11, cap, 13)
            cp11 -= done
            q11 += 0.245 * done
        if q10 < 58 and (prior_done or q9 <= 20):
            done = advance(cp10, 10 if prior_done else 1, 26)
            cp10 -= done
            q10 += 0.53 * done
        # Allow 30 minutes for exclusive solver measurements and barrier transitions.
        if m >= training + 30 and q10 < 58 and (prior_done or q9 < 6):
            cap = 5 if prior_done and q10 < 28 else 2
            done = advance(
                panels, cap, snapshot["p09_historical"]["eval"]["mean_seconds"] / 60
            )
            panels -= done
            q10 += eval_size * done
        if cp11 == 0:
            finished.setdefault("paired_loops", stamp(m))
        if cp10 == 0 and panels == 0:
            finished.setdefault("p10_compute", stamp(m))
        budget = speed / 60
        d = min(q9, budget)
        q9 -= d
        budget -= d
        d = min(q10, budget)
        q10 -= d
        budget -= d
        q11 = max(0, q11 - budget)
        if prior_done and not any((cp10, cp11, panels, q9, q10, q11)):
            finished["all_receipts"] = stamp(m + 15)
            return {
                "upload_gib_per_hour": speed,
                "duration_multiplier": scale,
                "estimated_remaining_gib": round(size, 1),
                **finished,
            }
    raise RuntimeError("capacity scenario did not converge")


if __name__ == "__main__":
    d = json.loads((HERE / "capacity.json").read_bytes())
    results = [
        scenario(d, rate, scale)
        for rate, scale in [(20, 1.0), (14, 1.04), (10, 1.08), (6.5, 1.12)]
    ]
    print(json.dumps(results, indent=2))
