"""Append complete verified X/D results to the control branch for the single main integrator."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control'

def git(*args):
    return subprocess.run(['git',*map(str,args)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout

while True:
    candidates=[*(DATA/'replay-inverse').glob('*.json'),*(DATA/'comparisons').glob('*.json'),
                *(DATA/'storage').glob('*.json'),DATA.parent/'release-volumes.json',DATA/'d-scientific-outcome.json']
    for p in sorted((DATA/'delivery').glob('*.json')):
        try: info=json.loads(p.read_text())
        except json.JSONDecodeError: continue  # The adjacent publisher is replacing a partial receipt.
        if info['status']=='verified':
            candidates.extend([p,DATA/'attempts'/p.name,DATA/'release.json'])
    paths=[p.relative_to(ROOT) for p in set(candidates) if p.is_file()]
    if paths:
        try:
            dirty=git('status','--porcelain','--',*paths)
            if dirty:
                git('add','--',*paths)
                git('commit','-qm','Record verified W62 controls and H storage acknowledgements','--',*paths)
                print(git('rev-parse','HEAD').decode().strip(),flush=True)
        except subprocess.CalledProcessError as err:
            if b'index.lock' not in (err.stderr or b''):raise
            # A human or source integrator can have the ordinary Git lock. The intact
            # per-path receipts remain on disk and will be reconsidered next iteration.
            print('Another Git operation owns the worktree index; pending receipts retained.',flush=True)
    time.sleep(25)
