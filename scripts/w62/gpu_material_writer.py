"""Pack newly recorded W62 material tables on CUDA without blocking the next physics interval."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import FunctionType
import zipfile

import numpy as np


class DeflatePayload:
    """Supply one precompressed raw DEFLATE member to the Python 3.12 ZIP writer."""

    def __init__(self, encoded):
        self.encoded = encoded

    def compress(self, data):
        return self.encoded

    def flush(self):
        return b''


def material_archive(path, native, binding, output):
    from nvidia import nvcomp

    temporary = path.with_suffix('.gpu-writing')
    started = time.monotonic()
    lock_path = Path(binding['nvcomp_path']).parent / 'material-deflate.lock'
    with zipfile.ZipFile(native) as source, zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as dest:
        for member in source.infolist():
            raw = source.read(member)
            if member.filename != 'cells.npy':
                dest.writestr(member.filename, raw)
                continue
            with lock_path.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                gpu_start = time.monotonic()
                codec = nvcomp.Codec(algorithm='Deflate', bitstream_kind=nvcomp.BitstreamKind.RAW,
                                     algorithm_type=4, device_id=0)
                on_device = nvcomp.as_array(np.frombuffer(bytearray(raw), dtype=np.uint8)).cuda()
                payload = codec.encode(on_device)
                encoded = bytes(payload.cpu())
                del payload, on_device, codec
                gpu_s = time.monotonic() - gpu_start
            info = zipfile.ZipInfo(member.filename)
            info.compress_type = zipfile.ZIP_DEFLATED
            with dest.open(info, 'w', force_zip64=True) as stream:
                # zipfile retains responsibility for the CRC, sizes, local header and central directory.
                stream._compressor = DeflatePayload(encoded)
                stream.write(raw)
            cell_stats = dict(raw_bytes=len(raw), compressed_bytes=len(encoded), crc32=member.CRC,
                              copy_encode_readback_s=gpu_s)
    temporary.replace(path)
    native.unlink()
    record = dict(file=path.name, pid=os.getpid(), backend='nvCOMP raw Deflate',
                  library_version=binding['nvcomp_version'], implementation=binding['id'],
                  wall_s=time.monotonic() - started, archive_bytes=path.stat().st_size, cells=cell_stats)
    with (output / 'gpu-material-chunks.jsonl').open('a') as log:
        log.write(json.dumps(record) + '\n')


class MaterialRecorder:
    def __init__(self, binding, output):
        self.binding = binding
        self.output = output
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='material-archive')
        self.pending = None
        self.failed = False

    def drain(self):
        if self.pending is not None:
            future, path, native = self.pending
            before_wait = time.monotonic()
            failure = future.exception()
            wait = time.monotonic() - before_wait
            with (self.output / 'gpu-material-wait.jsonl').open('a') as log:
                log.write(json.dumps(dict(file=path.name, physics_wait_for_writer_s=wait)) + '\n')
            self.pending = None
            if failure is not None:
                # The sealed file is itself the full original NPZ. Publish it on a codec
                # failure and record the failed encoding independently of robot outcomes.
                if native.exists():
                    native.replace(path)
                self.failed = True
                (self.output / 'gpu-material-error.json').write_text(json.dumps(
                    dict(file=path.name, error=repr(failure), implementation=self.binding['id'],
                         scientific_archive=str(path), pid=os.getpid())) + '\n')

    def savez_compressed(self, path, **arrays):
        self.drain()
        # Very early steps and small foot/rate packets keep the ordinary recorder.
        if self.failed or arrays['cells'].nbytes < (1 << 20):
            np.savez_compressed(path, **arrays)
            return
        # A sealed ordinary NPZ is the source for the writer. At most one pending native
        # archive per collector can use scratch space. Only completed outputs use .npz.
        native = path.with_suffix('.native-writing')
        with native.open('wb') as stream:
            np.savez(stream, **arrays)
        self.pending = self.worker.submit(material_archive, path, native, self.binding, self.output), path, native

    def __getattr__(self, name):
        return getattr(np, name)


def install(binding, output):
    from s1_go2_joint_material import JointMaterial
    import s1_w59_learner_critic as ledger

    import nvidia
    sys.path.insert(0, binding['nvcomp_path'])
    # D57's PyTorch wheel provides a regular nvidia package; attach the two
    # isolated nvCOMP subpackages to it only in this native collector.
    nvidia.__path__.append(str(Path(binding['nvcomp_path']) / 'nvidia'))
    recorder = MaterialRecorder(binding, output)
    original = JointMaterial.flush
    # Replace only this recorder's numpy binding. All other NumPy writers and all
    # material state updates keep their original functions.
    JointMaterial.flush = FunctionType(original.__code__, dict(original.__globals__, np=recorder),
                                       original.__name__, original.__defaults__, original.__closure__)
    save_record = ledger.atomic_json

    def save_after_material(path, data, *args, **kwargs):
        if path == output / 'result.json':
            recorder.drain()
        return save_record(path, data, *args, **kwargs)

    ledger.atomic_json = save_after_material
    return recorder

