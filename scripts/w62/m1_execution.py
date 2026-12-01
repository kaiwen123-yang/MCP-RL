#!/root/autodl-tmp/MCP-RL/work/envs/d57/bin/python
"""Run a registered W62 physics request with the established exact FP64 M1 packet cache."""
import ctypes
import json
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve()
IDENTITY = HERE.with_name('implementation.json')
PYTHON = '/root/autodl-tmp/MCP-RL/work/envs/d57/bin/python'


def install(binding, receipt):
    from s1_go2_r11_policy import PolicyMaterial

    attach = PolicyMaterial.attach
    library = ctypes.CDLL(binding['binary'])
    packet = library.w57_packet

    def attach_native(world, *args, **kwargs):
        result = attach(world, *args, **kwargs)
        obs = world.observer
        if getattr(obs, 'mode', None) != 'M1':
            return result
        previous = obs.native.w57_packet
        packet.argtypes, packet.restype = previous.argtypes, previous.restype
        where = Path(world.out) / 'w62-m1-execution.json'
        deployed = dict(receipt, pid=os.getpid(), observer_mode=obs.mode,
                        original_binary=obs.native._name, raw=str(world.out))
        publications=0
        def first_packet(*values):
            nonlocal publications
            code = packet(*values)
            publications+=1
            hits, misses = ctypes.c_uint64(), ctypes.c_uint64()
            library.w61_packet_counts(ctypes.byref(hits), ctypes.byref(misses))
            if hits.value:
                obs.native.w57_packet=packet
            elif publications>1:
                return code
            deployed.update(publication_physical_start_s=float(obs.time),publications_until_receipt=publications,
                            cells=int(values[1]), substeps=int(values[2]), native_return=int(code),
                            cache_hits=hits.value, cache_misses=misses.value)
            tmp = where.with_suffix('.writing')
            tmp.write_text(json.dumps(deployed, indent=2)+'\n')
            tmp.replace(where)
            return code
        obs.native.w57_packet = first_packet
        return result

    PolicyMaterial.attach = attach_native


def main(args):
    if args[:1] == ['-u']:
        args = args[1:]
    binding = json.loads(IDENTITY.read_text())
    job = os.environ['W62_M1_LEASE']
    receipt = dict(implementation=binding['id'], binary=binding['binary'], binary_sha256=binding['binary_sha256'],
                   launcher_sha256=binding['launcher_sha256'], lease=job,
                   frozen_runtime=os.environ['W62_M1_RUNTIME'])
    module = args[1] if args[:1] == ['-m'] else None
    script = None if module else Path(args[0])
    if script and script.name == 'split_budget.py' and args[1] in ('collect','measure'):
        # Its existing A/B launchers use sys.executable for their independently seeded children.
        sys.executable = str(HERE)
        sys.path[0] = str(script.resolve().parent)
        sys.argv = args
        runpy.run_path(str(script), run_name='__main__')
        return
    if module!='w62.learning.collect':
        os.execv(PYTHON,[PYTHON,*args])
    sys.path[0]=os.getcwd()
    install(binding,receipt)
    if 'reference_intermediates' in binding:
        maps=binding['reference_intermediates']
        runpy.run_path(maps['source'])['install'](maps,Path(args[args.index('--out') + 1]))
        receipt['reference_intermediates_sha256']=maps['sha256']
    if 'contact_classification' in binding:
        contact=binding['contact_classification']
        runpy.run_path(contact['source'])['install'](contact,Path(args[args.index('--out') + 1]))
        receipt['contact_classification_sha256']=contact['sha256']
    if 'material_recording' in binding:
        recording = binding['material_recording']
        runpy.run_path(recording['loader'])['install'](recording['source'])
        receipt['material_buffer_sha256'] = recording['sha256']
    if 'ordered_world_loader' in binding:
        world = runpy.run_path(binding['ordered_world_loader'])
        world['install'](binding, Path(args[args.index('--out') + 1]))
    sys.argv=[module,*args[2:]]
    if 'collector' in binding:
        receipt['collector_sha256'] = binding['collector_sha256']
        receipt['substep_recording'] = 'preallocated_float32_10000x58'
        if 'gpu_material_writer' in binding:
            output = Path(args[args.index('--out') + 1])
            writer = runpy.run_path(binding['gpu_material_writer'])['install'](binding, output)
            try:
                runpy.run_path(binding['collector'], run_name='__main__')
            finally:
                writer.worker.shutdown(wait=True)
                writer.drain()
        else:
            runpy.run_path(binding['collector'], run_name='__main__')
        return
    runpy.run_module(module,run_name='__main__',alter_sys=True)


if __name__=='__main__':
    main(sys.argv[1:])
