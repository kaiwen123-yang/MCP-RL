"""Render disjoint trailing F cases while the registered sender publishes earlier ones."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import multiprocessing

from w62 import release_volumes
from w62.publish_material_joint import OUT, POOL, WORK, f_movie, read


def pending():
    for outcome in sorted(WORK.glob('w62-f16-world-response-v4/*/*/*/outcome.json')):
        record = read(outcome)
        label = f"w62-f16-v4-{record['phase']}-{record['arm']}-{record['seed']}-{record['index']:02d}"
        lease = POOL/'jobs'/(label+'.json')
        receipt = OUT/'joint/delivery'/(label+'.json')
        if (not lease.is_file() or read(lease)['state'] != 'ended'
                or (receipt.is_file() and read(receipt)['status'] == 'verified')):
            continue
        yield label, outcome.parent, record['query_names']


def main():
    cases = list(pending())
    if len(cases)<3:
        return
    # The sender visits this same sorted list and blocks on this lock in
    # publish() after rendering its own case. Its current HTTP body is unaffected.
    label = cases[1][0]
    path = release_volumes.WORK/'labels'/(release_volumes.name_key(label)+'.lock')
    with path.open('a+b') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        available = list(pending())
        if not any(c[0]==label for c in available):
            return
        jobs = [directory/name for _,directory,names in cases[2:] for name in names
                if (directory/name/'result.json').is_file() and not (directory/name/'video.json').exists()]
        print(datetime.now().astimezone().isoformat(),'rendering',len(jobs),'after',label,flush=True)
        with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
            for directory, receipt in zip(jobs,pool.map(f_movie,jobs)):
                print(datetime.now().astimezone().isoformat(),directory, bool(receipt),flush=True)


if __name__=='__main__':
    main()
