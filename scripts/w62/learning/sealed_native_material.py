"""Deliver immutable full material ZIP groups ahead of the learned native case's terminal media."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from w62 import release_volumes as router
from w62.learning.publish import Publisher, delivery, read
from w62.learning.publisher_readiness import current_layout

POOL = Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool')
H_READY = Path('/root/autodl-tmp/.mcp-rl-w62-closed-20261130/material-first-ready.json')
ORDER = 'material_chunks_first'


def eligible_leases(revision):
    return (read(path) for path in sorted((POOL/'jobs').glob(f'w62-e-final-*-v032-*-{revision}.json')))


def close_groups(directory):
    # As in W58, the successor proves the previous numbered NPZ was sealed.
    # The last ZIP group can still grow and is never offered by this process.
    numbered = sorted(directory.glob('material-[0-9][0-9][0-9][0-9].npz'))
    members = []
    for index, path in enumerate(numbered[:-1]):
        if path.name != f'material-{index:04d}.npz':
            break
        members.append(('episode/' + path.name, path))
    groups, _ = delivery.release.groups_for(members, None, delivery.release.PART, material_first=True)
    return members, max(0, len(groups)-1)


def offer(worker, job):
    case = job['job'].removesuffix('-'+worker.revision)
    label = f'w62-E-{worker.revision}-{case}'
    target = worker.dest/'delivery'/(label+'.json')
    old = read(target) if target.is_file() else {}
    if old and (old.get('status')=='verified' or old.get('archive_order')!=ORDER):
        return False
    if job['state']!='running' and not old:
        return False
    directory = worker.raw/'final-originals'/case
    members, complete = close_groups(directory)
    if complete <= len(old.get('prepublished_member_signatures',{})):
        return False
    lock = router.WORK/'labels'/(router.name_key(label)+'.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a+b') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        sent = delivery.publish_parts(label, members, None, router, sealed_material=True)
        if sent:
            result=read(target)
            first=worker.dest/'first-sealed-native-material.json'
            if not first.exists():
                router.write(first, dict(lease=job['job'], state_at_offer=job['state'], archive_order=ORDER,
                    group_name=result['assets'][-1]['name'], asset=result['assets'][-1],
                    original_status=result['status'], scientific_credit=0,
                    observed=datetime.now().astimezone().isoformat(timespec='seconds')))
    if sent:
        worker.commit(case+' verified sealed material group')
    return sent


def main(revision):
    worker=Publisher(revision)
    state=worker.raw/'publisher-layout-runtime'
    state.mkdir(parents=True,exist_ok=True)
    with (state/'material-prefix-sender.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            gate=current_layout(worker.raw)
            h=read(H_READY) if H_READY.exists() else {}
            if gate and h.get('ready') and h.get('accepted_archive_order')==ORDER:
                activation=state/'material-prefix-activation.json'
                if not activation.exists():
                    router.write(activation, dict(at=datetime.now().astimezone().isoformat(timespec='seconds'),
                        preexisting_leases=[j['job'] for j in eligible_leases(revision)],archive_order=ORDER,
                        publication_handshake=str(state/'complete.json'),H_resolver=str(H_READY)))
                prior=set(read(activation)['preexisting_leases'])
                for job in eligible_leases(revision):
                    if job['job'] in prior:
                        continue
                    try:
                        offer(worker,job)
                    except router.TransportFailure as error:
                        print('Material upload interrupted',job['job'],str(error),flush=True)
                        break
            outcome=worker.dest/'outcome.json'
            if outcome.is_file() and read(outcome)['status'] in ('settled','settled_with_training_blockers'):
                return
            time.sleep(20)


if __name__=='__main__':
    main(sys.argv[1])

