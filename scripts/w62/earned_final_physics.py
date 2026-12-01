"""Offer earned W62 final physics to D57's shared pool; the original watcher owns all media."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from w62.learning.campaign import CASES, RESULT, RUN, SPEC, VERSIONS, head, leased
from w62.learning.final import LEDGER, ident


OWNER = Path(__file__).resolve().parents[2]
POOL = Path(os.environ.get('W61_POOL', '/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool'))
WORK = OWNER / 'work/w62/earned-final-physics'
STAGES = ('E30', 'E60', 'E300', 'E600')
SCRATCH = dict(E30=2.5, E60=4.5, E300=20., E600=40., short=12., recovered=20.)
TARGET = SPEC['training_events_per_head']


def read(path):
    return json.loads(path.read_bytes())


def status(path, value):
    tmp = path.with_suffix('.writing')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def capacity():
    cfg = read(POOL/'capacity.json')
    target = POOL/'capacity-target.json'
    selected = read(target)['target'] if target.exists() else cfg['physical_slots']
    return min(selected, cfg.get('trial_ceiling', cfg['physical_slots']), len(cfg['cpu_groups']))


def ready_heads():
    for seed in SPEC['learning_seeds']:
        for method in SPEC['training_methods']:
            label = head(method, seed)
            frozen = RESULT/label/f'freeze-{TARGET:05d}.json'
            if frozen.is_file():
                proof = read(frozen)
                if proof['cumulative_used'] != TARGET or proof['seed'] != seed or proof['method'] != method:
                    raise ValueError(f'Final freeze does not match {label}')
                yield method, seed


def next_jobs(heads):
    choices = []
    for method, seed in heads:
        label = head(method, seed)
        for case in CASES:
            for kind in STAGES:
                name = ident(method, seed, VERSIONS, case, kind, 'nominal')
                proof = LEDGER/label/(name + '-physical.json')
                if not proof.is_file():
                    choices.append((0, name, method, seed, case, kind, 'nominal'))
                    break
                if read(proof)['stage_status'] != 'passed':
                    break
            for kind in ('recovered', 'short'):
                for phase in ('U1', 'U2'):
                    name = ident(method, seed, VERSIONS, case, kind, phase)
                    if not (LEDGER/label/(name + '-physical.json')).is_file():
                        choices.append((1 if kind == 'recovered' else 2, name, method, seed, case, kind, phase))
    return sorted(choices)


def submit(choice):
    _, name, method, seed, case, kind, phase = choice
    cmd = [sys.executable, '-m', 'w62.learning.final', method, str(seed), str(VERSIONS), case, kind, phase]
    return leased(name, 1, cmd, 5., SCRATCH[kind])


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(['git','rev-parse','--short=12','HEAD'], text=True).strip()
    with (WORK/'dispatcher.lock').open('a') as guard, ThreadPoolExecutor(max_workers=len(read(POOL/'capacity.json')['cpu_groups']) + 1) as workers:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = {}
        offered = 0
        while True:
            for key, future in list(active.items()):
                if future.done():
                    rc = future.result()
                    print(key, 'lease returned', rc, flush=True)
                    del active[key]
            heads = list(ready_heads())
            choices = next_jobs(heads)
            cap = capacity()
            registered = {p.name[:-5]: read(p) for p in (POOL/'jobs').glob(f'w62-e-final-*-v{VERSIONS:03d}-*.json')}
            live = {key for key, value in registered.items() if value['state'] in ('running', 'waiting')}
            for choice in choices:
                key = choice[1] + '-' + revision
                if key in registered or key in active:
                    continue
                # One extra administrative ticket can represent an earned stage continuation
                # even when the normal ticket list is full. It obtains a real slot only from
                # the same shared lease as every other case.
                added = 1 if choice[5] in STAGES[1:] else 0
                if len(live | active.keys()) >= cap + added:
                    continue
                # The original and this submitter use the identical job lock, command and runtime.
                # Only the original watcher renders; this submitter never writes scientific receipts.
                active[key] = workers.submit(submit, choice)
                offered += 1
            state = dict(observed=datetime.now().astimezone().isoformat(timespec='seconds'),pid=os.getpid(),
                         frozen_heads=[head(m,s) for m,s in heads],eligible_without_physical_receipt=len(choices),
                         shared_capacity=cap,active_registered=len(live),outstanding_local=len(active),offered=offered,
                         planned_windows=120,deadline=None)
            status(WORK/'live.json', state)
            first = WORK/'first-offer.json'
            if offered and not first.exists():
                status(first, dict(state, leases=sorted(active)))
            if (RESULT/'training-lifecycle.json').is_file() and not choices and not active:
                return
            time.sleep(15)


if __name__ == '__main__':
    main()

