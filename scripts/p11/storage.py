"""Reuse the P10 archive verifier, scoped by P11 ticket prefix, marker and runtime."""

from p10.reclaim import main

from . import guard, plan

if __name__ == "__main__":
    main(plan, guard, plan.LABEL.lower() + "-reclaim.lock")
