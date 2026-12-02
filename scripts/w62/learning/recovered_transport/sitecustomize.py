"""Classify two release interruptions in recovered W62 senders at the file publication boundary."""
from functools import wraps
from hashlib import sha256
from pathlib import Path
import os
import sys


def install():
    from w62 import release_volumes as router

    original = router.publish_file
    claims = router.WORK / 'claims'
    prefix = 'GitHub did not confirm preservation of interrupted starter: '

    @wraps(original)
    def publish_file(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except FileNotFoundError as error:
            path = Path(error.filename) if error.filename else None
            if path is None or path.parent != claims or path.suffix != '.json':
                raise
            frame = error.__traceback__
            while frame is not None and frame.tb_frame.f_code is not router.live_claims.__code__:
                frame = frame.tb_next
            if frame is None:
                raise
            raise router.TransportFailure(f'Concurrent uploader released claim {path.name}') from error
        except RuntimeError as error:
            message = str(error)
            if not message.startswith(prefix) or not router.transient(message[len(prefix):]):
                raise
            raise router.TransportFailure(message) from error

    router.publish_file = publish_file
    digest = sha256(Path(__file__).read_bytes()).hexdigest()
    print(f'Release transport adapter pid={os.getpid()} sha256={digest}', flush=True)


senders = {
    'w62.learning.academic_delivery',
    'w62.learning.native_delivery',
    'w62.learning.parallel_final_delivery',
    'w62.learning.sealed_native_material',
}
if '-m' in sys.orig_argv and sys.orig_argv[sys.orig_argv.index('-m') + 1] in senders:
    install()
