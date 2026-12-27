"""Verify the small historical delta, optionally restore to a *new* directory.
Run with a full clone containing the published baseline. No untrusted data is executed.
"""
from pathlib import Path, PurePosixPath
import argparse, csv, hashlib, json, lzma, re, subprocess

ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/'docs/research/20261227-motion/storage'
BASE='8ba7fd04a3da65b09f319802bf1d92bfb71a690b'


def require(ok,why):
    if not ok:raise ValueError(why)


def source(key):
    return subprocess.check_output(['git','-C',str(ROOT),'cat-file','blob',key])


def reconstruct(r):
    method=r['method']
    if method=='text':return r['text'].encode()
    if method=='lines':
        require(re.fullmatch('[0-9a-f]{40}',r['source']),'source hash')
        original=source(r['source']).decode().splitlines(keepends=True)
        return ''.join(bit if isinstance(bit,str) else ''.join(original[bit[0]:bit[1]])for bit in r['diff']).encode()
    require(r['rev']==BASE,'base revision')
    payload=json.loads(source(BASE+':'+r['path']))
    if method=='append-attempt':
        change=r['diff']
        payload['attempts'].append(change['append'])
        payload.update({k:v for k,v in change.items()if k!='append'})
    elif method=='release-labels':
        require(len(payload)==6507,'original metadata list')
        for i,item in enumerate(payload):
            item['release_tag']='tm-s1-go2-local-readiness-r12-job-20261107T100149Z-w41-a-diagnostics-part%02d'%(1+i//900)
    else:raise ValueError('encoding')
    return (json.dumps(payload,indent=2)+'\n').encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-directory',type=Path,help='Optional, must not already exist')
    a=parser.parse_args()
    src=STORE/'metadata-delta.json.xz'
    obj=json.loads(lzma.decompress(src.read_bytes()))
    with (STORE/'recovery.csv').open(encoding='utf-8',newline='')as f:expected=list(csv.DictReader(f))
    require(obj['schema']==1 and len(expected)==len(obj['records']),'scope')
    if a.new_directory:
        dst=a.new_directory.resolve()
        dst.mkdir(parents=True,exist_ok=False)
    total=0
    for r,e in zip(obj['records'],expected):
        require(all(str(r[k])==e[k]for k in ('location','path','sha256','bytes','method')),'ledger')
        data=reconstruct(r)
        require(hashlib.sha256(data).hexdigest()==r['sha256']and len(data)==r['bytes'],'digest '+r['path'])
        total+=len(data)
        if a.new_directory:
            relative=PurePosixPath(r['location'])/r['path']
            require(not relative.is_absolute() and '..' not in relative.parts and
                    not any(':' in k or '\\' in k for k in relative.parts),'path')
            f=dst/relative
            require(f.resolve().is_relative_to(dst),'outside restoration root')
            f.parent.mkdir(parents=True,exist_ok=True)
            with f.open('xb')as handle:handle.write(data)
    print('verified',len(expected),'historical records',total,'bytes','extracted'if a.new_directory else'no files extracted')


if __name__=='__main__':main()
