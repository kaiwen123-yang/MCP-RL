from contextlib import contextmanager
import msvcrt
from pathlib import Path
import time

MASTER = Path('H:/MPC+RL/00_catalog/migration-20261130-w62-closed')

@contextmanager
def physical_archive_writer():
    with (MASTER/'physical-archive-writer.lock').open('a+b') as lock:
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if error.winerror not in (33, 36) and error.errno != 13:
                    raise
                time.sleep(1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
