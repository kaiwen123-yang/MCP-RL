"""Read just one identified original member from an older uncompressed upload volume."""
from .recover_w63_video import ROOT,REPO,check,hash_file
from pathlib import Path,PurePosixPath
import csv,hashlib,struct,zlib,subprocess,json,argparse,zipfile

BASE=ROOT/'docs/research/20261227-motion/storage'
OWNERS={720791657:'w41-new-evidence-01.zip',729850721:'w41-g2-20261108T034922Z-evidence-01.zip',
        730022113:'w43-r32-inputs-and-artifact.zip'}


def read_rows(name):
    with (BASE/name).open(encoding='utf8',newline='')as src:return list(csv.DictReader(src))


def index():
    files=read_rows('transfers.csv');a={int(z['asset']):z for z in files}
    rows=read_rows('transfer-members.csv')
    check(len(a)==len(files)==len(OWNERS)and set(a)==set(OWNERS),'scope')
    unique={}
    for i,r in a.items():
        check(r['name']==OWNERS[i]and int(r['bytes'])>0 and len(r['sha256'])==64,'identity')
        check(sum(int(q['asset'])==i for q in rows)==int(r['count']),'members')
    for z in rows:
        f=PurePosixPath(z['member']);asset=int(z['asset']);pair=(asset,str(f))
        check(asset in a and not f.is_absolute() and '..'not in f.parts and
              str(f)==z['member'] and pair not in unique,'member path')
        check(0<=int(z['bytes'])<=16*2**20 and len(z['sha256'])==64,'member boundary')
        unique[pair]=z
    return a,unique


def remote(a):
    url='repos/'+REPO+'/releases/assets/'+str(int(a['asset']))
    q=json.loads(subprocess.check_output(['gh','api',url]))
    check(q['state']=='uploaded' and q['id']==int(a['asset']) and q['name']==a['name']
          and q['size']==int(a['bytes'])and q['digest']=='sha256:'+a['sha256']
          and q['browser_download_url']==a['url'],'remote identity')
    return url


def member(z,a,path=None):
    check(z['asset']==a['asset'],'volume')
    n=int(z['bytes']);offset=int(z['offset'])
    if path:
        check(path.stat().st_size==int(a['bytes'])and hash_file(path)==a['sha256'],'local checksum')
        with zipfile.ZipFile(path)as f:
            info=f.getinfo(z['member'])
            check(info.header_offset==offset and info.file_size==n and info.compress_type==0,'local directory')
            b=f.read(info)
    else:
        url=remote(a)
        last=min(offset+1535+n,int(a['bytes'])-1)
        check(0<=offset<last,'bounded range')
        proc=subprocess.Popen(['gh','api','--allow-escape-sequences',url,'-H','Accept: application/octet-stream',
               '-H',f'Range: bytes={offset}-{last}'],stdout=subprocess.PIPE)
        try:
            body=proc.stdout.read(last-offset+2)
            check(len(body)==last-offset+1 and proc.wait()==0,'range')
        finally:
            if proc.poll()is None:proc.kill();proc.wait()
        check(body[:4]==b'PK\003\004'and struct.unpack_from('<H',body,8)[0]==0,'ZIP stored')
        name,extra=struct.unpack_from('<HH',body,26);start=30+name+extra
        check(body[30:30+name].decode()==z['member']and start+n<=len(body),'header')
        b=body[start:start+n]
    check(len(b)==n and zlib.crc32(b)==int(z['crc32'])and hashlib.sha256(b).hexdigest()==z['sha256'],'entry digest')
    return b


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset',type=int,choices=sorted(OWNERS))
    p.add_argument('--member');p.add_argument('--zip',type=Path);p.add_argument('--new-file',type=Path)
    q=p.parse_args()
    a,entries=index()
    if q.member is None:
        check(not q.zip and not q.new_file,'choose a member')
        print('index',len(entries),'members across',len(a),'existing assets')
        return
    check((q.asset,q.member)in entries,'exact path required')
    data=member(entries[q.asset,q.member],a[q.asset],q.zip)
    if q.new_file:
        with q.new_file.open('xb')as f:f.write(data)
    print('verified',q.asset,len(data),hashlib.sha256(data).hexdigest())


if __name__=='__main__':main()
