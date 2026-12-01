"""Transfer released frozen E native originals concurrently with ongoing training bundles."""
import fcntl
import os
import sys
import time

from w62 import release_volumes
from w62.learning.publish import Publisher, read


def main(revision):
    worker = Publisher(revision)
    with (worker.raw/'native-original-sender.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from w62.learning.publisher_readiness import attest
        attest('native', worker)
        print('Native original sender', os.getpid(), revision, flush=True)
        while True:
            try:
                worker.sync_native()
            except release_volumes.TransportFailure as error:
                print(error, flush=True)
            outcome = worker.dest/'outcome.json'
            if outcome.is_file() and read(outcome)['status'] in ('settled','settled_with_training_blockers'):
                return
            time.sleep(45)


if __name__ == '__main__':
    main(sys.argv[1])
