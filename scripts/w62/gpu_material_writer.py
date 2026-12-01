"""Pack newly recorded W62 material tables on CUDA without blocking the next physics interval."""
import ctypes
from functools import lru_cache
import fcntl
import json
import os
from pathlib import Path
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




@lru_cache(maxsize=1)
def compression_library(bundle):
    lib = ctypes.CDLL(str(bundle / 'material_deflate.so'))
    ptr = ctypes.c_void_p
    size = ctypes.c_size_t
    lib.w62_deflate_stride.argtypes = []
    lib.w62_deflate_stride.restype = size
    lib.w62_deflate_chunks.argtypes = [ptr, size, ptr, size, ptr, ptr, size]
    lib.w62_deflate_chunks.restype = ctypes.c_int
    lib.w62_join_deflate.argtypes = [ptr, size, ptr, size, ptr, size, ptr, ptr]
    lib.w62_join_deflate.restype = ctypes.c_int
    return lib


def encode_cells(raw, expected_crc, binding):
    lib = compression_library(Path(binding['gpu_material_writer']).parent)
    chunk_bytes = 65536
    count = (len(raw) + chunk_bytes - 1) // chunk_bytes
    stride = lib.w62_deflate_stride()
    if not stride:
        raise RuntimeError('nvCOMP could not determine the output stride')
    blocks = np.empty((count, stride), dtype=np.uint8)
    sizes = np.empty(count, dtype=np.uintp)
    error = ctypes.create_string_buffer(512)
    queue = Path(binding['nvcomp_path']).parent / 'material-deflate-batch.lock'
    with queue.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        start = time.monotonic()
        status = lib.w62_deflate_chunks(ctypes.c_char_p(raw), len(raw), blocks.ctypes.data, stride,
                                       sizes.ctypes.data, error, len(error))
        cuda_s = time.monotonic() - start
    if status:
        raise RuntimeError(error.value.decode(errors='replace') or f'nvCOMP status {status}')
    join_start = time.monotonic()
    joined = np.empty(int(sizes.sum()) + 6 * count, dtype=np.uint8)
    written, crc = ctypes.c_size_t(), ctypes.c_uint32()
    status = lib.w62_join_deflate(blocks.ctypes.data, stride, sizes.ctypes.data, count, joined.ctypes.data,
                                  joined.size, ctypes.byref(written), ctypes.byref(crc))
    if status or crc.value != expected_crc:
        raise ValueError(f'GPU material archive assembly failed: status={status}, CRC={crc.value}/{expected_crc}')
    stats = dict(raw_bytes=len(raw), compressed_bytes=written.value, crc32=expected_crc,
                 chunk_bytes=chunk_bytes, gpu_chunks=count, copy_encode_readback_s=cuda_s,
                 assemble_and_crc_s=time.monotonic() - join_start)
    return memoryview(joined)[:written.value], stats



def material_archive(path, native, binding, output):

    temporary = path.with_suffix('.gpu-writing')
    started = time.monotonic()
    with zipfile.ZipFile(native) as source, zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as dest:
        for member in source.infolist():
            raw = source.read(member)
            if member.filename != 'cells.npy':
                dest.writestr(member.filename, raw)
                continue
            encoded, cell_stats = encode_cells(raw, member.CRC, binding)
            info = zipfile.ZipInfo(member.filename)
            info.compress_type = zipfile.ZIP_DEFLATED
            with dest.open(info, 'w', force_zip64=True) as stream:
                # zipfile retains responsibility for the CRC, sizes, local header and central directory.
                stream._compressor = DeflatePayload(encoded)
                stream.write(raw)
    temporary.replace(path)
    native.unlink()
    record = dict(file=path.name, pid=os.getpid(), backend='nvCOMP batched raw Deflate',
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

