"""Read only the requested native members on H, reduce in memory, return measured scalars to D57."""
from contextlib import ExitStack
import ctypes
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import zipfile

from d_measure import measure

ARCH=Path('H:/MPC+RL')
BASE='/root/autodl-tmp/MCP-RL-w62-control'
SSH=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','autodl-d57']


def same_volume():
    vol=ctypes.create_unicode_buffer(260);code=ctypes.c_ulong()
    return bool(ctypes.windll.kernel32.GetVolumeInformationW('H:\\',vol,260,ctypes.byref(code),None,None,None,0)
                and vol.value=='AI_DATA_8TB' and code.value==0x6063F4DA)


def indexed(request):
    root=request['raw'].rstrip('/')+'/';needed={i['name'] for i in request['files']}
    batches={i['H_batch'] for i in request['files'] if i.get('H_batch')}
    candidates=[ARCH/'00_catalog'/('migration-20261130-w62-closed-'+b.removeprefix('batch-')) for b in sorted(batches)]
    candidates.extend(sorted((ARCH/'00_catalog').glob('migration-20261130-w62-closed-[0-9]*'),reverse=True))
    found={}
    for cat in dict.fromkeys(candidates):
        if needed==set(found):break
        if not (cat/'final.json').is_file() or not (cat/'complete-H-proof.json').is_file():continue
        proof=json.loads((cat/'complete-H-proof.json').read_text(encoding='utf-8'))
        if not proof.get('all_readback') or proof.get('serial')!='6063F4DA':continue
        with sqlite3.connect((cat/'archive-index.sqlite').as_uri()+'?mode=ro',uri=True) as c:
            query='select f.path,f.n,f.h,o.archive,o.member from files f join objects o on f.h=o.h and f.n=o.n where f.path>=? and f.path<?'
            for p,n,h,archive,member in c.execute(query,(root,root[:-1]+'0')):
                name=p[len(root):]
                if name in needed:found[name]=(n,h,archive,member,cat.name)
    return found


def ssh_result(returncode,error):
    if returncode==255:raise ConnectionError(error.decode(errors='replace')[-900:])
    if returncode:raise RuntimeError(error.decode(errors='replace')[-1000:])


def process(request):
    found=indexed(request)
    if len(found)!=len(request['files']):
        absent=[i for i in request['files'] if i['name'] not in found]
        if any(not i.get('online_at_request') for i in absent):
            return False,[i['name'] for i in absent]
        # Keep the still-live native files on D57. Send only H members that the original
        # owner no longer holds, in manifest order, directly to the reducer's stdin.
        with ExitStack() as handles:
            opened={};members=[]
            for item in request['files']:
                if item.get('online_at_request'):continue
                n,h,rel,member,batch=found[item['name']]
                if item.get('sha256') and item['sha256']!=h:raise ValueError('H candidate digest changed')
                item.update(bytes=n,sha256=h,H_batch=batch,stream_H=True)
                outer=(ARCH/rel).resolve()
                if not outer.is_relative_to(ARCH.resolve()):raise ValueError('Invalid H pack path')
                if member is not None and outer not in opened:opened[outer]=handles.enter_context(zipfile.ZipFile(outer))
                members.append((outer,member))
            cmd=SSH+['cd '+BASE+' && exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python scripts/w62/d_science.py --mixed-H']
            with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE) as ps:
                ps.stdin.write((json.dumps(request,separators=(',',':'))+'\n').encode())
                for outer,member in members:
                    with (opened[outer].open(member) if member is not None else outer.open('rb')) as src:
                        for block in iter(lambda:src.read(1024*1024),b''):ps.stdin.write(block)
                ps.stdin.close();error=ps.stderr.read();rc=ps.wait()
                ssh_result(rc,error)
        return True,[]
    with ExitStack() as files:
        opened={}
        def load(item):
            n,h,rel,member,_=found[item['name']]
            if item.get('sha256') and item['sha256']!=h:raise ValueError('H and native source disagree: '+item['name'])
            item.update(bytes=n,sha256=h)
            outer=(ARCH/rel).resolve()
            if not outer.is_relative_to(ARCH.resolve()):raise ValueError('H catalog location escapes the archive volume')
            if member is None:return outer.read_bytes()
            if outer not in opened:opened[outer]=files.enter_context(zipfile.ZipFile(outer,'r'))
            with opened[outer].open(member) as stream:return stream.read()
        packet=measure(request,load)
    packet['source_batches']=sorted({v[4] for v in found.values()})
    packet['H_volume_serial']='6063F4DA'
    raw=json.dumps(packet,allow_nan=False,separators=(',',':')).encode()
    check=subprocess.run(SSH+['cd '+BASE+' && exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python scripts/w62/d_science.py --accept-H'],input=raw,capture_output=True,timeout=180)
    ssh_result(check.returncode,check.stderr)
    return True,[]


def main():
    expected=hashlib.sha256(Path(__file__).with_name('d_measure.py').read_bytes()).hexdigest()
    handled=set();last_issue={}
    while True:
        if not same_volume():time.sleep(20);continue
        try:
            got=subprocess.run(SSH+['cat '+BASE+'/work/w62/d-science/pending.json'],stdin=subprocess.DEVNULL,capture_output=True,timeout=60)
        except subprocess.TimeoutExpired:
            time.sleep(15);continue
        if got.returncode:time.sleep(15);continue
        requests=json.loads(got.stdout)
        if requests['reducer_sha256']!=expected:raise ValueError('D57 reducer changed; refresh the scientific controller code')
        if requests['settled']:return
        for name,request in requests['queries'].items():
            key=(request['input_spec'],tuple(request['ends']))
            if key in handled:continue
            if not same_volume():break
            try:success,missing=process(request)
            except (ConnectionError,subprocess.TimeoutExpired):
                # Receipt transport may stop after the D57 calculation already committed.
                # The next authoritative pending query, keyed by input digest, decides whether to resend.
                break
            except OSError as error:
                if same_volume() and getattr(error,'winerror',None) not in (21,55,64,1167):raise
                break
            if success:
                handled.add(key);print(name,request['ends'],'verified native members',len(request['files']),flush=True)
            elif last_issue.get(name)!=missing:
                print('Awaiting archive members',name,missing,flush=True);last_issue[name]=missing
        time.sleep(15)


if __name__=='__main__':main()
