"""Independent, same-lease experiment manager for each frozen P13 queue."""

import importlib
import os
import sys
from p07.common import check
from p12 import engine


def main():
    lane = os.environ["P13_TRACK"]
    check(lane in ("c", "r", "r1", "g", "h", "l", "l1", "l2", "j", "d"), "unknown experiment")
    plan = importlib.import_module("p13." + ("gpu" if lane in "ghljd" else lane))
    check(plan.LABEL == "P13" + lane.upper(), "queue")
    engine.plan = plan
    if sys.argv[1:2] == ["worker"]:
        from p10.worker import main as execute

        execute(sys.argv[2], plan, engine, plan.run)
    elif sys.argv[1:] == ["storage"]:
        from p10.reclaim import main as reclaim

        reclaim(plan, engine, plan.LABEL + "-reclaim.lock")
    else:
        engine.main()


if __name__ == "__main__":
    main()
