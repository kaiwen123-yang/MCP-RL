"""P03-dev-F02: split the observed W63 support clocks before intervening.

Units are 2 ms control ticks until serialization. A WAIT has no swing of its
own. The legacy clock may refer to the very same swing on two such commands.
"""
from bisect import bisect_left
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
JOBS = Path("/root/autodl-tmp/MCP-RL-w63/work/w63/jobs")
OUT = ROOT / "work/p03/F02"
DIGEST = "d1d42adad5023dadde3775419427dc54e7944796f399b45c6c59983b1be5e1e8"
FIELDS = ("lift", "confirmed_pair", "bearing", "bearing40", "new_choice",
          "nominal_gate", "actual_release", "legacy_next")
LEGS = ("FL", "FR", "RL", "RR")


def require(value, why):
    if not value:
        raise ValueError(why)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def tick(t):
    return int(round(t*500))


def continuous(mask, length=21):
    # 21 consecutive closed samples span 20 intervals = 40 ms at 500 Hz.
    x = np.flatnonzero(mask)
    if len(x) < length:
        return None
    endings = x[length-1:][x[length-1:]-x[:len(x)-length+1] == length-1]
    return int(endings[0]) if len(endings) else None


def evaluate(p, start, end, commits, issues):
    store = p/"w55-f"
    contacts = [json.loads(s) for s in (store/"contact-events.jsonl").read_bytes().splitlines() if s]
    rec = [json.loads(s) for s in (store/"handover-requests.jsonl").read_bytes().splitlines() if s]
    replies = {tick(x["actual_liftoff_s"]):x for x in rec if x["stage"] == "executed"}
    arrays = []
    for path in sorted(store.glob("control-*.npz")):
        with np.load(path) as z:
            arrays.append((np.rint(z["time"]*500).astype(int), z["measured_grf"][:,:,2],
                           z["confirmed_contact"], z["load_bearing_contact"]))
    times, fz, confirmed, loaded = map(np.concatenate, zip(*arrays))
    require(len(times) > 0 and np.all(np.diff(times) == 1), "control discontinuity")
    first = int(times[0])
    lifts = [x for x in contacts if x["kind"] == "liftoff_committed"]
    ticks = [tick(x["time_s"]) for x in lifts]
    touch = {e["target_event_id"]:tick(e["time_s"]) for e in contacts if e["kind"] == "actual_touchdown"}
    decisions = [tick(x["t"]) for x in commits]
    rows = []
    for i, (cmd, now) in enumerate(zip(commits, issues, strict=True)):
        t = tick(now["t"])
        require(now["option"] == cmd["option"] and t <= decisions[i], "commit alignment")
        row = dict(issue_ms=2*(t-start), commit_ms=2*(decisions[i]-t),
                   mode=cmd["option"], followup_ms=2*(end-t), wait=bool(cmd["option"]==2))
        pair = cmd["pair"]
        j = bisect_left(ticks, decisions[i])
        metrics = dict.fromkeys(FIELDS)
        if j < len(ticks):
            lift = lifts[j]
            require({LEGS[k] for k in pair} == set(lift["legs"]), "wrong diagonal")
            both = [touch.get(k) for k in lift["target_event_ids"]]
            require(len(both)==2, "swing pair")
            metrics["lift"] = ticks[j]
            row["lift_serial"] = j
            if all(b is not None for b in both):
                td = max(both)
                require(td >= ticks[j], "touch predates swing")
                metrics["confirmed_pair"] = td
                limit = ticks[j+1]+1 if j+1 < len(ticks) else end
                block = slice(td-first, limit-first)
                both_on = (confirmed[block][:,pair] & loaded[block][:,pair] & (fz[block][:,pair]>0.)).all(1)
                for key, n in (("bearing", 1), ("bearing40", 21)):
                    k = continuous(both_on, n)
                    metrics[key] = td+k if k is not None else None
                # Next observed *opportunity* is the first B0 decision after this
                # liftoff, not automatically the instant of mechanical release.
                pos = bisect_left(decisions, ticks[j]+1)
                if pos < len(decisions) and decisions[pos]<limit:
                    metrics["new_choice"] = decisions[pos]
                if j+1 < len(ticks):
                    nxt = lifts[j+1]
                    hand = nxt["handover"]
                    k = ticks[j+1]
                    require(hand["ready"] and set(hand["support_legs"]) == set(pair) and
                            td <= k and both_on[-1], "release evidence")
                    metrics["actual_release"] = k
                    # Native first_zero_eligible_s uses the nominal ramp and
                    # measured trajectory. It is not an executable counterfactual.
                    witness = replies.get(k)
                    z = witness and witness.get("first_zero_eligible_s")
                    metrics["nominal_gate"] = tick(z) if z is not None else None
        row.update({a:None if b is None else 2*(b-t) for a,b in metrics.items()})
        rows.append(row)
    for r, nxt in zip(rows, rows[1:]):
        if nxt["actual_release"] is not None:
            r["legacy_next"] = nxt["actual_release"] + nxt["issue_ms"] - r["issue_ms"]
        r["successor_wait"] = nxt["wait"]
        r["same_lift_as_next"] = "lift_serial" in r and r["lift_serial"] == nxt.get("lift_serial")
    return rows, len(times)


def summarize(rows):
    retained = [x for x in rows if x["followup_ms"] >= 2500]
    # One transfer per non-WAIT owner. Raw old clocks retain all WAIT rows.
    owned = [x for x in retained if not x["wait"]]
    out = dict(commands=len(rows), waits=sum(r["wait"] for r in rows), retained=len(retained),
               owned=len(owned), repeated_lift=sum(x.get("same_lift_as_next",False) for x in rows),
               old_all_witnessed=sum(x["legacy_next"] is not None for x in rows))
    for field in FIELDS:
        source = retained if field == "legacy_next" else owned
        times = [x[field] for x in source if x[field] is not None]
        out[field] = dict(n=len(source), witnessed=len(times),
            quantiles_ms=np.percentile(times,[0,50,95,100]).tolist() if times else None,
            by_ms={str(h):sum(v<=h for v in times) for h in (350,500,700,1000,1500,2400)})
    out["actual_release_with_next_command"] = {
        k:dict(n=len(z), median_ms=float(np.median(z)) if z else None)
        for k, match in (("wait",True),("other",False))
        for z in [[x["actual_release"] for x in owned if x.get("successor_wait")==match and
                   x["actual_release"] is not None]]}
    return out


def main():
    require(os.environ.get("W61_SLOTS"), "W61 lease required")
    manifest = ROOT/"docs/research/20261210-s1-native/p2-return-pose.json"
    require(sha(manifest)==DIGEST, "W63 manifest")
    OUT.mkdir(parents=True, exist_ok=False)
    arms = {"C0":[], "C1":[]}
    detail = {}
    controls = 0
    with (OUT/"events.jsonl").open("x") as stream:
        for name, meta in sorted(json.loads(manifest.read_bytes())["rows"].items()):
            job, arm = name.rsplit("-",1)
            path = JOBS/job/arm
            require(sha(path/"trajectory.npz")==meta["sha256"], name)
            r = json.loads((path/"result.json").read_bytes())
            require(r["code"] == "60f305f6ac67fc4b48385e779f6b97b5cc23cca7", name)
            commits, issues = [[x for x in r["events"] if x["event"]==k] for k in ("support_commit","option_issued")]
            rows,n = evaluate(path,tick(r["query_start_s"]),tick(r["query_end_s"]),commits,issues)
            controls += n
            for row in rows:
                stream.write(json.dumps(dict(track=name, **row))+"\n")
            arms[arm[-2:]].extend(rows)
            detail[name] = summarize(rows)
            print(name,n,len(rows),flush=True)
    agg = {k:summarize(v) for k,v in arms.items()}
    require(controls==759516 and len(detail)==64, "old control denominator")
    for k, n, w, retained, count350 in (("C0",2362,2286,2090,122),("C1",1975,1876,1768,16)):
        r = agg[k]
        require((r["commands"],r["old_all_witnessed"],r["retained"]) == (n,w,retained)
                and r["legacy_next"]["by_ms"]["350"] == 0 and
                sum(x["followup_ms"]>=2500 and x["actual_release"] is not None and
                    x["actual_release"]<=350 for x in arms[k]) == count350, "legacy crosscheck")
    save(OUT/"tracks.json", detail)
    report = dict(id="P03-dev-F02", manifest_sha256=DIGEST, controls=controls, tracks=len(detail),
        families=16, event_sha256=sha(OUT/"events.jsonl"), arms=agg, physics_steps=0,
        scope="Observed W63 simulated control, 2.5 s followup subset. Quantiles min/median/p95/max. "
              "WAIT shares the next motion. Only non-WAIT owners contribute to current-pair summaries. "
              "Bearing40 requires 21 consecutive confirmed, loaded, positive-force samples through release "
              "or earlier. New choice is observed B0 availability. Nominal gate is original zero-ramp proxy. "
              "Actual release requires native gate. No causal claim from successor conditioning.")
    save(OUT/"result.json",report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
