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
    native_entry = script and script.name in ('original_entry.py','legacy_entry.py')
    if native_entry:
        root = script.resolve().parents[3]
        sys.path[:0] = [str(root/p) for p in ('scripts','scripts/w61/learning','src','work/upstreams/mujoco_mpc/python')]
    elif module in ('w62.learning.collect','w62.learning.final','w62.learning.reachable'):
        sys.path[0] = os.getcwd()
    else:
        os.execv(PYTHON,[PYTHON,*args])
    install(binding, receipt)
    if native_entry or module=='w62.learning.final':
        import s1_go2_r11_protocol as protocol
        original_identity=protocol.case_identity
        def case_identity(*args,**kwargs):
            data,_=original_identity(*args,**kwargs)
            data['w62_m1_packet_execution']=binding['binary_sha256']
            return data,protocol.stable_digest(data)
        protocol.case_identity=case_identity
    if module:
        sys.argv = [module,*args[2:]]
        runpy.run_module(module,run_name='__main__',alter_sys=True)
    else:
        sys.path[0] = str(script.resolve().parent)
        sys.argv = args
        runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':
    main(sys.argv[1:])
