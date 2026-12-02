from contextlib import contextmanager
import msvcrt
from pathlib import Path
import time

@contextmanager
def ssh_handshake():
    path = Path(__file__).resolve().parent.parent/'direct-ssh-handshakes.lock'
    with path.open('a+b') as lock:
        while True:
            for slot in range(4):
                lock.seek(slot)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno != 13 and error.winerror not in (33, 36):
                        raise
            else:
                time.sleep(0.1)
                continue
            break
        try:
            yield
        finally:
            lock.seek(slot)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)

