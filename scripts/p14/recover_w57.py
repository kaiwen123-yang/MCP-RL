"""Verify one W57 scratch member from the original GitHub ZIP. Never overwrite any path."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import zlib

D=Path(__file__).resolve().parents[2]/'docs/research/20261227-motion/storage'
INDEX=D/'w57-scratch.csv'


def check(ok,message):
    if not ok:raise ValueError(message)


def index():
    meta=json.loads((D/'w57-proof.json').read_text(encoding='utf8'))
    check(hashlib.sha256(INDEX.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==meta['sha256'],'index')
    with INDEX.open(encoding='utf8',newline='')as f:rows=list(csv.DictReader(f))
    check(meta['files']==len(rows)==len({(r['label'],r['member'])for r in rows})==2020,'index count')
    check(len({r['asset_id']for r in rows})==41 and len(meta['labels'])==7,'archive count')
    for r in rows:
        check(r['label'] in meta['labels']and re.fullmatch('w57-m1-[a-z0-9-]+',r['label']),'label')
        check(re.fullmatch(r'episode/material-\d+\.npz',r['member'])and r['asset_id'].isdigit(),'asset or path')
        check(re.fullmatch(r'[a-f0-9]{64}',r['sha256'])and re.fullmatch(r'[a-f0-9]{64}',r['archive_sha256']),'digests')
        start,data,packed,size,end=(int(r[x])for x in ['offset','body','packed','size','archive_size'])
        check(0<=start<data<=start+512 and 0<packed<=64<<20 and data+packed<=end and 0<size<=64<<20,'bounds')
    return rows


def recover(r,archive=None):
    a,b,n,u=(int(r[k])for k in ('offset','body','packed','size'))
    count=b-a+n
    if archive:
        with Path(archive).open('rb')as f:
            own=hashlib.sha256()
            while part:=f.read(1<<20):own.update(part)
            check(own.hexdigest()==r['archive_sha256'],'local archive digest')
            f.seek(a);data=f.read(count)
    else:
        endpoint='repos/kaiwen123-yang/MCP-RL/releases/assets/'+r['asset_id']
        cmd=['gh','api',endpoint,'-H','Accept: application/octet-stream','-H',f'Range: bytes={a}-{a+count-1}']
        with subprocess.Popen(cmd,stdout=subprocess.PIPE)as p:
            data=p.stdout.read(count+1)
            if len(data)>count:p.terminate()
            check(p.wait()==0,'GitHub range')
    check(len(data)==count,'body')
    magic,_,flags,method,_,_,crc,size,original,nm,extra=struct.unpack_from('<IHHHHHIIIHH',data)
    check(magic==0x04034b50 and not flags and method==8 and crc==int(r['crc'])and size==n and original==u,'header')
    check(b-a==30+nm+extra and data[30:30+nm].decode()==r['member'],'name')
    stream=zlib.decompressobj(-15)
    value=stream.decompress(data[b-a:],u+1)
    check(stream.eof and not stream.unused_data and len(value)==u and zlib.crc32(value)==crc,'DEFLATE')
    check(hashlib.sha256(value).hexdigest()==r['sha256'],'content')
    return value


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--label')
    ap.add_argument('--member')
    ap.add_argument('--archive',type=Path)
    ap.add_argument('--new-file',type=Path)
    args=ap.parse_args()
    rows=index()
    if not any(vars(args).values()):
        print('Index verified',len(rows),'members')
        return
    matches=[r for r in rows if r['label']==args.label and r['member']==args.member]
    check(len(matches)==1,'specify one label and exact member')
    r=matches[0]
    raw=recover(r,args.archive)
    if args.new_file:
        with args.new_file.open('xb')as f:f.write(raw)
    print('Verified',r['member'],len(raw),r['sha256'])


if __name__=='__main__':
    main()
