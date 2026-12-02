"""Deliver closed E native evaluations on the D57 academic route, claiming idle labels only."""
import fcntl
import os
from pathlib import Path
import sys
import time

from w62 import release_volumes
from w62.learning.publish import Publisher, delivery, read


class AcademicSender(Publisher):
    part_workers = 1

    def publish(self, label, items, video=None):
        identity = f'w62-E-{self.revision}-{label}'
        receipt = self.dest/'delivery'/(identity+'.json')
        if receipt.is_file() and read(receipt)['status'] == 'verified':
            return False
        # The primary and native workers use this same lock in delivery.publish().
        label_lock = release_volumes.WORK/'labels'/(release_volumes.name_key(identity)+'.lock')
        with label_lock.open('a+b') as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            if receipt.is_file() and read(receipt)['status'] == 'verified':
                return False
            print('Claimed closed output', identity, flush=True)
            delivery.publish_parts(identity, items, video, release_volumes, part_workers=self.part_workers)
        self.commit(label+' verified D57 delivery')
        return True

    def next_curve(self):
        for record in sorted(self.ledger.glob('*/w62-e-curve-*.json'), reverse=True):
            case = Path(read(record)['raw'])
            movie = case/'complete.mp4'
            if movie.is_file() and self.publish(record.stem, [('episode',case),('curve.json',record)], movie):
                return


def main(revision):
    os.environ['W62_E_RELEASE_UPLOAD_ROUTE'] = 'academic'
    job = AcademicSender(revision)
    with (job.raw/'academic-original-sender.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from w62.learning.publisher_readiness import attest
        attest('academic', job)
        print('D57 academic E sender', os.getpid(), revision, flush=True)
        while True:
            try:
                job.publish_native(reverse=True)
                job.next_curve()
            except release_volumes.TransportFailure as error:
                print(error, flush=True)
            end = job.dest/'outcome.json'
            if end.is_file() and read(end)['status'] in ('settled', 'settled_with_training_blockers'):
                return
            time.sleep(15)


if __name__ == '__main__':
    main(sys.argv[1])
