"""P03-dev-CD01. Run audit and run independently under the shared W61 lease."""
from pathlib import Path
import argparse
import json
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("audit", "run"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if os.environ.get("CODEX_HOOK") != "0" or not os.environ.get("W61_SLOTS"):
        raise RuntimeError("D57 requires CODEX_HOOK=0 and the shared W61 lease")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.mode == "audit":
        from .cdaudit import audit as action
    else:
        from .cdsim import run as action
    result = action(root)
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
