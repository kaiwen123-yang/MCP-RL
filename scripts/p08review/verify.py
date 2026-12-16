"""Local smoke and integrity checks for the review. No training or network."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2

base = Path(__file__).resolve().parents[2]
out = base / "results/terrain_memory/p08/iros_review"
ev = out / "evidence"


def table(name):
    with (ev / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((ev / (name + ".json")).read_bytes())


ledger = read("ledger")
assert ledger["ready"] and ledger["done"] == ledger["delivered"] == 665
assert len({row["job"] for row in table("sources")}) == ledger["checked_jobs"] == 676
assert sum(k["done"] for k in ledger["queues"].values()) == 665
assert len(table("learning")) == 288 and len(table("all_panels")) == 108
assert len(table("clips")) == 14 and len(table("subgroups")) == 360
assert len(table("by_seed")) == 12 and len(table("forecast")) == 14
z = read("effects")
for arm in ["coupled", "peak"]:
    rows = [v for v in table("by_seed") if v["arm"] == arm]
    assert all(sum(int(x) for k, x in row.items() if k not in ("arm", "seed")) == 960 for row in rows)
    assert sum(int(v["pass"]) for v in rows) == z[arm]["passed"]
    assert (
        z[arm]["passed"]
        + z[arm]["full_miss"]
        + sum(int(v[j]) for v in rows for j in ["early", "wait", "late", "pre"])
        == 5760
    )
assert z["both_survive"] == {"n": 4944, "coupled": 4540, "peak": 4461}
assert (
    sum(int(a) for row in table("transitions") for k, a in row.items() if k != "coupled_vs_peak") == 5760
)
assert read("extension_checks")["progress"]["fixed"]["track"] == 832
assert read("extension_checks")["progress_and_upright"]["oracle"] == 866
assert [int(x["selected"]) for x in table("forks") if x["scope"] == "all"] == [522, 622, 775]
assert len(list((out / "video").glob("*.mp4"))) == 10
assert (out / "comparison.png").is_file()
index = (out / "index.html").read_text(encoding="utf8")
md = (out / "README.md").read_text(encoding="utf8")
media = []
for i, file in enumerate(sorted((out / "video").glob("*.mp4"))):
    assert file.stem in index and file.name in md
    capture = cv2.VideoCapture(str(file))
    assert capture.get(cv2.CAP_PROP_FPS) == 50
    count = 600 if i < 7 else 800
    for j in range(count):
        success, frame = capture.read()
        assert success and frame.shape == (720, 1280, 3)
    assert not capture.read()[0]
    capture.release()
    media.append(
        {
            "file": "video/" + file.name,
            "bytes": file.stat().st_size,
            "frames": count,
            "fps": 50,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        }
    )
assert sum(v["frames"] for v in media) == 6600
if "--write-manifest" in sys.argv:
    (ev / "videos.json").write_bytes((json.dumps(media, indent=2) + "\n").encode())
assert media == read("videos")
for doc in (
    out / "README.md",
    out / "CONTROL.md",
    base / "docs/research/20261216-p09/README.md",
    Path(__file__).parent / "README.md",
):
    for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf8")):
        if link.startswith(("https://", "#")):
            continue
        assert (doc.parent / link.split("#")[0]).exists(), (doc, link)
print(
    "OK: 676 identities, 108 panels, paired counts, forks, 6600 decoded video frames and document links"
)
