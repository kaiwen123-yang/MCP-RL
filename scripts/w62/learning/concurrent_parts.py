"""Upload distinct canonical parts while one process owns the case and its manifest."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
import multiprocessing
import time


def send_part(module, path, name):
    return import_module(module).publish_file(path, name)


def publish(parts, directory, width, prepare, room, router, progress):
    completed = {}
    pending = {}

    def collect(future):
        index, path, signature, packed, started = pending.pop(future)
        item = future.result()
        item['source_signature'] = signature
        item['transfer_verify_wall_s'] = time.monotonic() - started
        if packed:
            item['prepare_wall_s'] = packed[1] - packed[0]
        path.unlink()
        completed[index] = item
        progress([completed[key] for key in sorted(completed)])

    # Each child has a distinct GitHub POST identity; only the parent writes the manifest.
    with ProcessPoolExecutor(max_workers=width, mp_context=multiprocessing.get_context('fork')) as pool:
        try:
            for index, part in enumerate(parts):
                while pending and (len(pending) >= width or not room(directory, part[1])):
                    collect(next(as_completed(pending)))
                prior, path, signature, packed = prepare(directory, part)
                if prior is not None:
                    completed[index] = prior
                    continue
                started = time.monotonic()
                future = pool.submit(send_part, router.__name__, path, part[0])
                pending[future] = (index, path, signature, packed, started)
        finally:
            # Preserve accepted siblings even if another transfer lost its response.
            first_error = None
            for future in as_completed(tuple(pending)):
                try:
                    collect(future)
                except Exception as error:
                    if first_error is None:
                        first_error = error
            if first_error is not None:
                raise first_error
    return [completed[index] for index in range(len(parts))]
