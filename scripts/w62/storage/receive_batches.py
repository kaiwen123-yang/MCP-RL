"""Receive each immutable D57 batch into the intended H disk, retaining its independent lookup."""
import ctypes
import json
import msvcrt
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path('H:/MPC+RL')
MASTER=ROOT/'00_catalog/migration-20261130-w62-closed'
SRC=ROOT/'00_catalog/migration-20261130-project-process'
REMOTE='/root/autodl-tmp/.mcp-rl-w62-closed-20261130'
SSH=[sys.executable,str(MASTER/'tools/h_direct_ssh.py')]

def media():
    label=ctypes.create_unicode_buffer(260);serial=ctypes.c_ulong()
    return (ctypes.windll.kernel32.GetVolumeInformationW('H:\\',label,260,ctypes.byref(serial),None,None,None,0)
            and label.value=='AI_DATA_8TB' and serial.value==0x6063F4DA)

def receive(batch):
    tag='migration-20261130-w62-closed-'+batch.split('-')[1]
    out=ROOT/'00_catalog'/tag
    if (out/'final.json').is_file():
        ack=subprocess.run(SSH+['test -f '+REMOTE+'/'+batch+'/H-client-final.json'],stdin=subprocess.DEVNULL,timeout=65)
        if ack.returncode==0:return
    tools=out/'tools';tools.mkdir(exist_ok=True,parents=True)
    for path in [ROOT/'99_transfer_logs'/tag,ROOT/'90_incoming'/tag,ROOT/'40_support_evidence'/tag.removeprefix('migration-')/'videos']:
        path.mkdir(exist_ok=True,parents=True)
    program=(SRC/'tools/receive_process.py').read_text(encoding='utf-8-sig')
    program=program.replace("TAG='migration-20261130-project-process'",'TAG='+repr(tag)).replace(
        "PAY=ROOT/'40_support_evidence/20261130-project-process'","PAY=ROOT/'40_support_evidence'/TAG.removeprefix('migration-')").replace(
        "REMOTE='/root/autodl-tmp/.mcp-rl-project-process-20261130'",'REMOTE='+repr(REMOTE+'/'+batch))
    program=program.replace("for name in ('migration-20261128-w61-cold'", "for name in [*(p.name for p in (ROOT/'00_catalog').glob('migration-20261130-*') if (p/'final.json').is_file() and p.name!=TAG),'migration-20261128-w61-cold'").replace("'migration-20261122'):","'migration-20261122']:")
    # Small rolling batches benefit from indexed lookup in the previous content-addressed catalogs.
    program=program.replace("query='select h,n,archive,member from objects not indexed'","query='select h,n,archive,member from objects where h in ('+','.join('?' for _ in needed)+')' if len(needed)<=500 else 'select h,n,archive,member from objects not indexed'").replace('in c.execute(query):','in c.execute(query,tuple(needed) if "?" in query else ()):')
    program=program.replace("('selection.json','protected-replay-paths.json','videos-plan.json','transfer-start.json')","('selection.json','protected-replay-paths.json','videos-plan.json','transfer-start.json','candidate-provenance.json')")
    # Each network worker owns one disjoint pack through streaming and full H readback.
    program=program.replace('with ThreadPoolExecutor(2) as net,ThreadPoolExecutor(1) as disk:',
                            'with ThreadPoolExecutor(4) as net,ThreadPoolExecutor(1) as disk:')
    helper=Path(__file__).with_name('archive_hash_catalog.py')
    (tools/'archive_hash_catalog.py').write_bytes(helper.read_bytes())
    program=program.replace('            if not needed:break',
        '            if not needed:break\n'
        '            from archive_hash_catalog import possible_hashes\n'
        '            needed=possible_hashes(c,p,needed)\n'
        '            if not needed:continue')
    lines=program.splitlines(keepends=True)
    matches=[i for i,line in enumerate(lines) if line.startswith("SSH=['ssh'")]
    if len(matches)!=1:
        raise ValueError('Expected the registered H transfer SSH command')
    lines[matches[0]]="SSH=[sys.executable,"+repr(str(MASTER/'tools/h_direct_ssh.py'))+"]\n"
    program=''.join(lines)
    code=tools/'receive_process.py';code.write_text(program,encoding='utf-8')
    (out/'读取原件.py').write_bytes((SRC/'读取原件.py').read_bytes())
    log=ROOT/'99_transfer_logs'/tag/'receiver.log'
    with log.open('a',encoding='utf-8') as stream:
        ret=subprocess.run([sys.executable,'-u',str(code)],stdout=stream,stderr=subprocess.STDOUT)
    if ret.returncode:
        detail=log.read_text(encoding='utf-8',errors='replace')[-2200:]
        # Resume only a lost SSH/media transfer at the already verified pack boundary.
        if not media() or any(x in detail.lower() for x in ('connection closed','timed out','broken pipe','connection reset','interrupted ssh stream','network is unreachable')):
            return
        raise RuntimeError(detail)

if __name__=='__main__':
    # Select a physical network card only. A changed address must never silently
    # redirect a new archival subprocess to the machine's default tunnel.
    import os
    if not os.environ.get('W62_H_DIRECT_IFINDEX') or not os.environ.get('W62_H_DIRECT_IP'):
        command = ("$n=Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | "
                   "ForEach-Object {Get-NetIPConfiguration -InterfaceIndex $_.ifIndex} | "
                   "Where-Object {$_.IPv4DefaultGateway -and $_.IPv4Address} | Select-Object -First 1; "
                   "if (-not $n) {exit 1}; [pscustomobject]@{index=$n.InterfaceIndex;"
                   "address=@($n.IPv4Address)[0].IPAddress} | ConvertTo-Json -Compress")
        interface=json.loads(subprocess.check_output(['powershell','-NoProfile','-Command',command],text=True))
        os.environ.update(W62_H_DIRECT_IFINDEX=str(interface['index']), W62_H_DIRECT_IP=interface['address'])
    owner=(MASTER/'receiver.lock').open('a+b');owner.seek(0);msvcrt.locking(owner.fileno(),msvcrt.LK_NBLCK,1)
    while True:
        if not media():
            time.sleep(15);continue
        try:
            query=subprocess.run(SSH+['cat '+REMOTE+'/state.json'],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=65)
        except subprocess.TimeoutExpired:
            time.sleep(15);continue
        if query.returncode==0:
            data=json.loads(query.stdout)
            batch=data['current']
            if batch and re.fullmatch(r'batch-[0-9]{4,}',batch):receive(batch)
            (MASTER/'source-state.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        time.sleep(15)

