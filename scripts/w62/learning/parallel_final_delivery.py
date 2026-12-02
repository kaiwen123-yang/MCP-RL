"""Use idle transfer capacity for distinct W62 final archives and sealed material groups."""
import argparse
import fcntl
import hashlib
import os
import time
from pathlib import Path

from w62 import release_volumes as volumes
from w62.learning.academic_delivery import AcademicSender
from w62.learning.publish import read
from w62.learning.publisher_readiness import current_layout
from w62.learning.sealed_native_material import H_READY, ORDER, eligible_leases, offer


def rotation(label, lane):
    key = f'{lane}/{label}'.encode()
    return hashlib.blake2s(key, digest_size=8).digest()


def closed_cases(worker, lane):
    candidates = []
    for path in worker.ledger.glob('final-evaluation/*/*-v032-*-physical.json'):
        label = path.name.removesuffix('-physical.json')
        receipt = worker.dest/'delivery'/(f'w62-E-{worker.revision}-{label}.json')
        if receipt.is_file() and read(receipt)['status'] == 'verified':
            continue
        media = path.with_name(label+'-media.json')
        if not media.is_file():
            continue
        priority = int(worker.part_workers > 1 and '-e600-' not in label)
        candidates.append(((priority,rotation(label, lane)), label, media, path))
    for _, label, media, path in sorted(candidates):
        raw = Path(read(path)['raw'])
        if not raw.is_dir():
            continue
        items = [('episode',raw),('receipt.json',path)]
        for suffix in ('.json','-resolved.json'):
            native = path.with_name(label+suffix)
            if native.is_file():
                items.append(('native/'+native.name,native))
        if worker.publish(label,items,Path(read(media)['path'])):
            return label
    return None


def sealed_cases(worker, lane):
    activation = worker.raw/'publisher-layout-runtime/material-prefix-activation.json'
    if not activation.is_file() or not current_layout(worker.raw) or not H_READY.is_file():
        return None
    h = read(H_READY)
    if not h.get('ready') or h.get('accepted_archive_order') != ORDER:
        return None
    excluded = set(read(activation)['preexisting_leases'])
    running = [j for j in eligible_leases(worker.revision)
               if j['state']=='running' and j['job'] not in excluded]
    for job in sorted(running, key=lambda j: rotation(j['job'], lane)):
        if offer(worker, job):
            return job['job']
    return None


def main(revision, lane, route, prefer, part_workers=1, prepared_workers=0):
    route = 'academic'  # All invocations, including already registered lane names, use AutoDL.
    os.environ['W62_E_RELEASE_UPLOAD_ROUTE'] = route
    worker = AcademicSender(revision)
    worker.part_workers = part_workers
    location = worker.raw/'parallel-final-delivery'
    location.mkdir(parents=True,exist_ok=True)
    with (location/f'lane-{lane}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print('started',os.getpid(),lane,route,prefer,flush=True)
        if prepared_workers:
            from w62.learning.prepared_part_delivery import run
            return run(prepared_workers)
        order = (sealed_cases,closed_cases) if prefer=='sealed' else (closed_cases,sealed_cases)
        while True:
            try:
                case = order[0](worker,lane) or order[1](worker,lane)
            except volumes.TransportFailure as error:
                print('transport interruption',str(error),flush=True)
                time.sleep(15)
                continue
            if case:
                print('verified',time.time(),case,flush=True)
                continue
            outcome=worker.dest/'outcome.json'
            if outcome.exists() and read(outcome)['status'] in ('settled','settled_with_training_blockers'):
                return
            time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('revision')
    parser.add_argument('lane',type=int)
    parser.add_argument('route',choices=['academic','direct'])
    parser.add_argument('prefer',choices=['sealed','closed'])
    parser.add_argument('--part-workers',type=int,default=1,choices=range(1,5))
    parser.add_argument('--prepared-workers',type=int,choices=range(1,13),default=0)
    a=parser.parse_args()
    main(a.revision,a.lane,a.route,a.prefer,a.part_workers,a.prepared_workers)

