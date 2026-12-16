"""Rebuild a temporary analysis cache from a read-only SSH connection, serially.
Never creates server files, imports the training runtime, or opens a GPU device.
Skip existing cache entries. Use a fresh local directory for a clean rerun.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from pull import ROOT, get, pull

if __name__ == "__main__":
    cache = Path(sys.argv[1])
    cache.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 2:
        public = Path(sys.argv[2])
        public.mkdir(exist_ok=True, parents=True)
        proof = json.loads(get("proof.py"))
        (public / "ledger.json").write_bytes((json.dumps(proof, indent=2) + "\n").encode())
        sources = json.loads(get("proof.py", "--assets"))
        pd.DataFrame(sources).to_csv(public / "sources.csv", index=False, lineterminator="\n")
    for name, script, args in [
        ("lines.json.gz", "lines.py", ()),
        ("forces.npz", "forces.py", (ROOT,)),
        ("shadow.json.gz", "shadow.py", ()),
        ("menu.json.gz", "menu.py", ()),
        ("tail.json.gz", "tail.py", ()),
        ("fork.npz", "fork_replay.py", ()),
    ]:
        if not (cache / name).exists():
            (cache / name).write_bytes(get(script, *args))
    for arm in ("coupled", "peak"):
        for seed in range(8011, 8017):
            pull(cache, "summary", arm, seed)
        for item in (
            "now 8014 350 363",
            "now 8015 241",
            "now 8016 351",
            "straight 8016 351",
            "now 8012 123",
            "now 8013 123",
        ):
            panel, seed, *worlds = item.split()
            pull(cache, panel, arm, seed, *worlds)
