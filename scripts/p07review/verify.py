"""Recompute key P07 review statistics using the small, published tables only."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import csv
import hashlib
import json
import math


ROOT = Path(__file__).resolve().parents[2] / "results/terrain_memory/p07/review"


def table(name):
    with (ROOT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def validate():
    failures = table("falls.csv")
    braking = table("stops.csv")
    pairs = table("pairs.csv")
    passed = table("combo-success.csv")
    assert [len(g) for g in [failures, braking, pairs, passed]] == [367, 221, 2220, 744]
    cases = {r["id"]: r for r in failures + braking}
    assert len(cases) == 588
    panels = [r for r in table("../rigid-stages.csv") if r["arm"] == "coupled"]
    assert len(panels) == 18
    for group, field in [(failures, "fall_late"), (braking, "lost_settle")]:
        counts = Counter((r["seed"], r["panel"]) for r in group)
        assert all(counts[r["seed"], r["panel"]] == int(r[field]) for r in panels)
    linked = defaultdict(set)
    valid = {r["id"] for r in passed}
    for r in pairs:
        failure, control = r["failure"], r["control"]
        case = cases[failure]
        assert failure != control and control.split("-", 1)[1] == failure.split("-", 1)[1]
        assert r["matched_sha"] == case["command_sha"] and r["kind"] == case["kind"]
        assert r["control"] not in linked[failure]
        if r["kind"] == "fall":
            assert control in valid
        linked[failure].add(control)
    assert len(set.union(*linked.values())) == 1356
    assert Counter(r["kind"] for r in pairs) == {"fall": 1308, "stop": 912}
    for key, row in cases.items():
        assert int(row["control_count"]) == len(linked[key]) >= 2
        assert {i.split("-")[0] for i in linked[key]} == set(row["pass_seeds"].split())
        assert row["warning"] == "0"
    for row in failures:
        assert row["group"].startswith("unseen_combo_")
        assert float(row["final_z"]) > .12 and float(row["final_tilt"]) > math.degrees(math.acos(.36))
        assert row["move_before"] == row["dense_settle"] == "True"
        assert 0 < int(row["first_switch_ms"]) <= 1000
        assert int(row["gap400_ms"]) < int(row["rear_below1_ms"]) < int(row["trigger_ms"])
        assert int(row["both_raised_ms"]) <= int(row["trigger_ms"])
    assert sum(r["recovery"] == "True" for r in failures) == 344
    assert sum(int(r["front_80_ms"]) <= int(r["gap400_ms"]) for r in failures) == 347
    assert sum(r["swap_before_gap"] == r["total_exchanges"] for r in failures) == 366
    assert sum(int(r["end_ms"]) > 0 and float(r["end_tilt"]) > 40 for r in passed) == 11
    assert sum(float(r["front_2s_pct"]) > float(r["pass_front_2s_pct"]) for r in failures) == 366
    for k in ["first_switch_ms", "front_80_ms", "gap400_ms", "swap_before_gap", "rear_below1_ms",
              "both_raised_ms", "tilt_15_ms", "front_sat_ms", "trigger_ms", "front80_lead_ms"]:
        print(k, median(float(r[k]) for r in failures if r[k]))
    for row in braking:
        assert row["group"].startswith("stop_short_")
        assert float(row["end_speed"]) <= .05 and int(row["over_samples"]) >= 1
        assert row["long_good600"] == "True"
    assert Counter(r["mode"] for r in braking) == {
        "late_first_low": 66, "over_at_200_after_low": 29, "rebound_after_200": 126}
    for key, n in [("speed50_pass", 60), ("lateral_dominant", 151),
                   ("long_good400", 10), ("long_good500", 209)]:
        assert sum(r[key] == "True" for r in braking) == n
    assert sum(float(r["near_force_N"]) > 300 for r in braking) == 158
    assert sum(float(r["near_force_N"]) > 300 and int(r["force_offset_ms"]) == 2 for r in braking) == 127
    for k in ["peak_speed", "pass_peak_speed", "first_low_ms", "last_over_ms", "over_samples"]:
        print(k, median(float(r[k]) for r in braking))

    page = (ROOT / "index.html").read_text(encoding="utf8")
    records = json.loads(page.split('<script id="payload" type="application/json">')[1].split("</script>")[0])
    assert {r["id"] for r in records} == set(cases) and len(records) == len(cases)
    for r in records:
        row = cases[r["id"]]
        assert set(r["controls"]) == {int(i) for i in row["pass_seeds"].split()}
        assert len(r["series"]) == 4
        for signal in r["series"]:
            assert len(signal["bad"]) == len(signal["good"]) == len(r["t"])
        if r["kind"] == "stop":
            assert abs(max(r["series"][0]["bad"][99:]) - float(row["peak_speed"])) < .000006
        else:
            assert r["t"][-1] == int(row["trigger_ms"])
    videos = json.loads((ROOT / "video/manifest.json").read_text(encoding="utf8"))
    assert len(videos["videos"]) == 5
    for clip in videos["videos"]:
        path = ROOT / "video" / clip["name"]
        assert clip["decoded_frames"] == 300 and clip["bytes"] == path.stat().st_size
        assert clip["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert path.name in page
        sample = videos["comparisons"][str(clip["pair"]) + "_failure"]
        control = videos["comparisons"][str(clip["pair"]) + "_reference"]
        def key(d):
            return f"{d['seed']}-{d['panel']}-{d['world']}"
        assert key(control) in linked[key(sample)] and sample["input_digest"] == control["input_digest"]
    print("Verified 18 panels, 588 failures, 2220 pairs, 744 combination successes, 5 replays and HTML.")


if __name__ == "__main__":
    validate()
