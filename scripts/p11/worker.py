"""One authorized W61 job. No cloud commands, training or GPU work."""

import sys

from p10.worker import main

from . import guard, plan


def execute(out, r, rev):
    if r["kind"] == "control":
        from .control import run

        return run(out, *r["args"])
    if r["kind"] == "report":
        from .report import run

        return run(out, r)
    raise ValueError(r["kind"])


if __name__ == "__main__":
    main(sys.argv[1], plan, guard, execute)
