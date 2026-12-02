"""Install the W62 sealed-reader sources onto the existing H catalog and keep site SSH settings."""
from pathlib import Path
import hashlib
import json
import os
import shutil

MASTER=Path('H:/MPC+RL/00_catalog/migration-20261130-w62-closed')
TEMPLATE=MASTER.parent/'migration-20261130-project-process/tools/receive_process.py'
HERE=Path(__file__).resolve().parent
FILES=('archive_ssh_handshake.py','transfer_owner.py','h_readback_pack.py',
       'receive_sealed_groups.py','receive_sealed_window.py','receive_persistent_sealed.py')

def install(target,data):
    pending=target.with_name(target.name+'.install')
    pending.write_bytes(data);os.replace(pending,target)

def update_direct(target):
    source=target.read_text(encoding='utf-8')
    if 'def direct_transport(' in source:return
    if 'with ssh_handshake():' not in source:
        start=source.index('        sock.connect(');end=source.index('            transport=client',start)
        connect,client,keys,*settings=source[start:end].splitlines(keepends=True)
        source=source[:start]+client+keys+'            from archive_ssh_handshake import ssh_handshake\n            with ssh_handshake():\n'+'        '+connect+''.join('    '+line for line in settings)+source[end:]
    start=source.index('def run(command):');cfg=source.index('    host=',start);ch=source.index('            with transport.open_session',cfg)
    entry=source.index("if __name__=='__main__'",ch)
    connection=source[cfg:ch].replace("compress=command.startswith('cat ') and command.endswith('/candidate-provenance.json')","compress=compress")
    channel=''.join(line[4:] if line.startswith('    ') else line for line in source[ch:entry].splitlines(True))
    a=channel.index('            ch.exec_command(');b=channel.index('            request=',a)
    channel=channel[:a]+'            ch.exec_command(official_command(command))\n'+channel[b:]
    guard=source[start:cfg].split('\n',1)[1]
    wrapper=(source[:start]+'from contextlib import contextmanager\n\n@contextmanager\ndef direct_transport(compress=False):\n'+connection+'            yield transport\n\ndef official_command(command):\n'+guard
             +"    return 'source /root/autodl-tmp/MCP-RL-w62/scripts/w62/official_egress.sh && export PATH=/root/autodl-tmp/MCP-RL/work/envs/d57/bin:$PATH && '+command\n\ndef run(command):\n    with direct_transport(command.startswith('cat ') and command.endswith('/candidate-provenance.json')) as transport:\n"+channel+source[entry:])
    install(target,wrapper.encode())

def main():
    for name in FILES:install(MASTER/'tools'/name,(HERE/name).read_bytes())
    update_direct(MASTER/'tools/h_direct_ssh.py')
    data=TEMPLATE.read_bytes();text=data.decode().replace('\r\n','\n')
    if 'with physical_archive_writer():' not in text:
        before='        receive()\n'
        after="""        if TAG.startswith('migration-20261130-w62-closed-'):
            import sys
            shared = ROOT/'00_catalog/migration-20261130-w62-closed/tools'
            sys.path.insert(0, str(shared))
            from transfer_owner import physical_archive_writer
            with physical_archive_writer():
                receive()
        else:
            receive()
"""
        if text.count(before)!=1:raise RuntimeError('Missing registered receiver entry point')
        sep='\r\n' if b'\r\n' in data else '\n'
        install(TEMPLATE,text.replace(before,after).replace('\n',sep).encode())
    data=TEMPLATE.read_bytes();text=data.decode().replace('\r\n','\n')
    if 'def retire_verified(' not in text:
        end="    media()\n    cp=subprocess.run(SSH+[TOOL+'retire']"
        entry='            with physical_archive_writer():\n                receive()\n        else:\n            receive()'
        if text.count(end)!=1 or text.count(entry)!=1:raise RuntimeError('Missing transfer and retirement boundary')
        text=text.replace(end, '    return meta,proof,n,b,h,reuse_b,total\n\n'
                              'def retire_verified(meta,proof,n,b,h,reuse_b,total):\n'+end)
        text=text.replace(entry,'            with physical_archive_writer():\n                verified=receive()\n'
                          '        else:\n            verified=receive()\n        retire_verified(*verified)')
        sep='\r\n' if b'\r\n' in data else '\n'
        install(TEMPLATE,text.replace('\n',sep).encode())
    p=MASTER/'transfer-width.json';config=json.loads(p.read_text())
    config.update(workers=40,combined_physical_limit=40,ssh_handshakes=4,metadata_workers=3,
                  direct_helper_sha256=hashlib.sha256((MASTER/'tools/h_direct_ssh.py').read_bytes()).hexdigest(),
                  deployed_sha256=hashlib.sha256(TEMPLATE.read_bytes()).hexdigest())
    install(p,(json.dumps(config,indent=2)+'\n').encode())

if __name__=='__main__':main()

