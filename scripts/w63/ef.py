"""W63 E/F finite work registration and executable entry point."""
import argparse
import os
import sys
from pathlib import Path
from w63.ef_cost import JOBS, write

def entry(name,slots=1,deps=()):
    return dict(id=name,slots=slots,deps=list(deps),argv=[sys.executable,'-u','-m','w63.ef',name])

def jobs(root):
    return [entry('EF-option-clock-originals')]

def run(job):
    if job=='EF-option-clock-originals':
        from w63.ef_replay import run
    else:
        raise ValueError(job)
    return run(job)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('job')
    name=ap.parse_args().job
    (JOBS/name).mkdir(parents=True,exist_ok=True)
    write(JOBS/name/'receipt.json',dict(run(name),id=name,pid=os.getpid(),deadline=None,
                                        wall_deadline_enabled=False,kill_on_conversation_end=False))
