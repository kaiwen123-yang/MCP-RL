"""Reproduce the one-core burst timing diagnostics on a new standalone process.
Run only from the frozen P11 checkout with the D57 environment. Reads no test split.
"""


def main():
    import hashlib
    import json
    import os
    import subprocess as sp
    import time
    from pathlib import Path
    from types import SimpleNamespace

    from p04 import xdr_world as x
    from p10.qp_bench import load_examples

    x.load_modules()
    from p11.lanes import run_one

    f = Path(
        "/root/autodl-tmp/MCP-RL-p04-34948efdff17/work/p04/P04-dev-PX10-control-dev-1504/short_brake-twin/qp_sample.npz"
    )
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "7d72d14371ac3e4ff88ae0c720679b1f3d485b1f3889b4b598283811482732ab"
    )
    rows = load_examples(f, "mpc")
    freq = Path("/sys/devices/system/cpu/cpu18/cpufreq/scaling_cur_freq")
    if not (
        set(os.sched_getaffinity(0)) == {18}
        and os.getenv("CODEX_HOOK") == "0"
        and os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and os.getpriority(os.PRIO_PROCESS, 0) >= 10
    ):
        raise ValueError("new CPU-only low-priority subprocess required")

    def run(m):
        r = rows[m]
        ea, er, n = r["settings"]
        e = SimpleNamespace(
            cfg={"qp": {"eps_abs": ea, "eps_rel": er, "max_iter": int(n)}}
        )
        first, last, u, s, err = run_one(
            e, (r["P"], r["q"], r["A"], r["lo"], r["hi"], "mpc", 0.0, None)
        )
        assert not err
        return (
            round((last - first) * 1e-6, 4),
            hashlib.sha256(u.tobytes()).hexdigest(),
            s["iterations"],
        )

    original = [run(j) for j in range(3)]
    r = []
    for i in range(6):
        for j in range(3):
            for mode in [0, 1024] if (i + j) % 2 == 0 else [1024, 0]:
                sp.run(
                    ["uclampset", "-m", str(mode), "-p", str(os.getpid())],
                    stdout=sp.DEVNULL,
                    check=True,
                )
                time.sleep(0.29)
                before = int(freq.read_text())
                dt, h, n = run(j)
                after = int(freq.read_text())
                assert (h, n) == original[j][1:]
                r.append([i, j, mode, before, after, dt, n])
    print(
        json.dumps(
            {
                "at": time.time(),
                "input": str(f),
                "source": hashlib.sha256(f.read_bytes()).hexdigest(),
                "cpu": 18,
                "columns": [
                    "repeat",
                    "matrix",
                    "uclamp_min",
                    "freq_khz_before",
                    "freq_khz_after",
                    "wall_ms",
                    "iterations",
                ],
                "all_equal": True,
                "rows": r,
            }
        )
    )


if __name__ == "__main__":
    main()
