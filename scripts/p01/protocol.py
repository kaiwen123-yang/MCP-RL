"""Immutable input panel and scientific actions. Frozen W63 records remain read-only."""
import json, subprocess, hashlib
from pathlib import Path
from p01.value import R

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT/'experiments/terrain_memory/p01/dev.json'
JOBS = ROOT/'work/w63/jobs'
DATA = ROOT/'docs/research/20261210-p01'
ID = 'p01-v1-'
H = ['loaded','fresh']


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(valid, what):
    if not valid:
        raise ValueError(what)


def head():
    return subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip()


def check():
    cfg = read(CFG)
    for name, digest in cfg['sources'].items():
        require(sha(R/name)==digest,name)
    a = read(R/'b1-timing-admission.json')
    c = read(R/'r1-contact.json')['branches']
    cases = {}
    for k, v in a['evidence'].items():
        if not v['eligible']:
            continue
        timed = read(R/(k.replace('rv3-value','b1-timed')+'.json'))
        require(v['R1']['eligible'] and all(x['passing'] for x in v['R2'].values()),k)
        require(timed['paired_public'] and timed['parent']==k and
                sorted(b['history'] for b in timed['branches'])==sorted(H) and
                all(b['accepted'] and abs(b['prior_transfer']['new_s']-.09)<1e-9
                    for b in timed['branches']),k)
        detour = [b['history'] for b in c if b['decision']==3 and b['parent']==k and b['proposed_lift_ordinal']==2]
        cases[ID+k.removeprefix('rv3-value-')] = dict(parent=k,arms=[0,1]+([3] if sorted(detour)==sorted(H) else []))
    require(cases==cfg['cases'] and sum(len(c['arms'])*2 for c in cases.values())==22,'panel drift')
    return dict(ok=True,cases=cases,cap=22,stage='development',old_tickets=0)


if __name__=='__main__':
    print(json.dumps(check()))
