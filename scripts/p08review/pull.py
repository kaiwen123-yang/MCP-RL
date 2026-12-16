"""Local-only writer. Read P08 arrays through one serial, idle-priority SSH stream."""

import io
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOST = os.getenv("P08_HOST", "autodl-d57")
ROOT = "MCP-RL-p04-cb4921852235/work/p04"
ENGINE = "MCP-RL-p04-3ae68421af29"
READ = (
    "cd /root/autodl-tmp && export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "
    "MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' && "
    f"exec ionice -c 3 nice -n 19 taskset -c 18 {ENGINE}/work/envs/d57/bin/python -B - "
)


def get(script, *args):
    return subprocess.check_output(
        ["ssh", "-T", "-o", "BatchMode=yes", HOST, READ + shlex.join(list(map(str, args)))],
        input=(HERE / script).read_bytes(),
    )


def pull(directory, mode, arm, seed, *worlds):
    path = directory / ("-".join(map(str, [mode, arm, seed, *worlds])) + ".npz")
    if path.exists():
        return
    t = time.monotonic()
    raw = get("extract.py", ROOT, mode, arm, seed, *worlds)
    with np.load(io.BytesIO(raw)) as z:
        print(path.name, len(raw), len(z.files), round(time.monotonic() - t, 1), flush=True)
    path.write_bytes(raw)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 2:
        for arm in ["coupled", "peak"]:
            pull(out, sys.argv[2], arm, *sys.argv[3:])
    else:
        for seed in range(8011, 8017):
            for arm in ["coupled", "peak"]:
                pull(out, "summary", arm, seed)
