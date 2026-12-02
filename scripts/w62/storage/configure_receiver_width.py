"""Set the W62 H transfer width for future generated batch children, without replacing a live receiver."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('H:/MPC+RL')
MASTER = ROOT/'00_catalog/migration-20261130-w62-closed'
TEMPLATE = ROOT/'00_catalog/migration-20261130-project-process/tools/receive_process.py'
ORIGINAL = '    with ThreadPoolExecutor(2) as net,ThreadPoolExecutor(1) as disk:'
CONFIGURED = """    net_workers = 2
    if TAG.startswith('migration-20261130-w62-closed-'):
        policy = ROOT/'00_catalog/migration-20261130-w62-closed/transfer-width.json'
        net_workers = json.loads(policy.read_text(encoding='utf-8'))['workers']
    with ThreadPoolExecutor(net_workers) as net,ThreadPoolExecutor(1) as disk:"""


def install(workers):
    label=ctypes.create_unicode_buffer(260)
    serial=ctypes.c_ulong()
    ok=ctypes.windll.kernel32.GetVolumeInformationW('H:\\',label,260,ctypes.byref(serial),None,None,None,0)
    if not ok or label.value!='AI_DATA_8TB' or serial.value!=0x6063F4DA:
        raise RuntimeError('The registered H volume is required')
    raw = TEMPLATE.read_bytes()
    text = raw.decode('utf-8-sig')
    # Preserve the existing operational template, including its line endings and
    # original two streams when it is invoked outside the W62 batch generator.
    eol = '\r\n' if '\r\n' in text else '\n'
    block = CONFIGURED.replace('\n',eol)
    if text.count(ORIGINAL)==1:
        updated = raw.replace(ORIGINAL.encode(), block.encode(),1)
    elif block in text:
        updated = raw
    else:
        raise ValueError('Cannot locate the H receiver network-pool declaration')
    policy = MASTER/'transfer-width.json'
    changelog = dict(workers=workers,scope='new W62 batch children',disk_readback_workers=1,
                     source_sha256=hashlib.sha256(raw).hexdigest(),
                     deployed_sha256=hashlib.sha256(updated).hexdigest())
    temporary=policy.with_suffix('.writing')
    temporary.write_text(json.dumps(changelog,indent=2)+'\n',encoding='utf-8')
    os.replace(temporary,policy)
    if updated!=raw:
        temporary=TEMPLATE.with_suffix('.width-writing')
        temporary.write_bytes(updated)
        os.replace(temporary,TEMPLATE)
    print(json.dumps(changelog))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('workers',type=int,choices=(4,6,8))
    install(parser.parse_args().workers)

