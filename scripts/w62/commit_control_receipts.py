"""Append complete verified X/D results to the control branch for the single main integrator."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control'

def git(*args):
    return subprocess.check_output(['git',*map(str,args)],cwd=ROOT)

while True:
    candidates=[*(DATA/'replay-inverse').glob('*.json'),*(DATA/'comparisons').glob('*.json')]
    for p in sorted((DATA/'delivery').glob('*.json')):
        try: info=json.loads(p.read_text())
        except json.JSONDecodeError: continue  # The adjacent publisher is replacing a partial receipt.
        if info['status']=='verified':
            candidates.extend([p,DATA/'attempts'/p.name,DATA/'release.json'])
    paths=[p.relative_to(ROOT) for p in set(candidates) if p.is_file()]
    if paths:
        dirty=git('status','--porcelain','--',*paths)
        if dirty:
            git('add','--',*paths)
            git('commit','-qm','Record newly verified W62 control evidence','--',*paths)
            print(git('rev-parse','HEAD').decode().strip(),flush=True)
    time.sleep(25)
