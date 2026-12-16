"""Record binary endpoints across already scored action branches to bound selection."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

root = Path("MCP-RL-p04-569d3f8ca149/work/p04")
table = []
for i in range(90):
    if i % 5 >= 3:
        continue
    p = root / f"P04-dev-P8-r-{i:02}"
    r = json.loads((p / "result.json").read_bytes())
    raw = (p / "cases.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == r["files"]["cases.json"]
    doc = json.loads(raw)
    for j in range(64):
        y = {"block": i, "world": j + 320}
        for z in doc["rows"][j::64]:
            assert z["world"] == j + 320
            y[z["arm"]] = int(z["strict"] and z["full16"])
            for k in ("end12_deg", "end16_deg"):
                y[z["arm"] + "_" + k] = z[k]
        table.append(y)
sys.stdout.buffer.write(gzip.compress(json.dumps(table).encode()))
