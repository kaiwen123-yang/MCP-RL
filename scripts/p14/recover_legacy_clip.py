"""Restore one identified MP4, including both occurrences of duplicate ZIP names."""
from pathlib import Path
import argparse,hashlib,csv,struct,zlib,subprocess,zipfile
from .recover_w63_video import check,ROOT,REPO,hash_file

INDEX=ROOT/'results/terrain_memory/p14/motion-20261227/history/d57-movies.csv'


def table():
    with INDEX.open(encoding='utf8',newline='')as fh:rows=[r for r in csv.DictReader(fh)if r['source']=='zip-member']
    check(len(rows)==len({r['sha256']for r in rows})==161,'ZIP index')
    return rows


def partial(r):
    a=int(r['header_offset']);n=int(r['packed_bytes']);m=int(r['asset_bytes'])
    high=min(m-1,a+n+1535)
    check(0<=a<high<m and 0<n<8*2**20 and 0<int(r['bytes'])<8*2**20,'member size')
    check(r['asset_id'].isdigit(),'identifier')
    cmd=['gh','api','repos/'+REPO+'/releases/assets/'+r['asset_id'],'-H','Accept: application/octet-stream',
         '-H',f'Range: bytes={a}-{high}']
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE)
    try:
        data=proc.stdout.read(high-a+2)
        check(len(data)==high-a+1 and proc.wait()==0,'range response')
    finally:
        if proc.poll()is None:proc.kill();proc.wait()
    check(data[:4]==b'PK\x03\x04'and len(data)>=30,'ZIP header')
    name,extra=struct.unpack_from('<HH',data,26)
    check(data[30:30+name].decode()==r['member'],'archive path')
    start=30+name+extra
    compressed=data[start:start+n]
    method=int(r['method'])
    check(len(compressed)==n and struct.unpack_from('<H',data,8)[0]==method and method in (0,8),'compression')
    if method==0:return compressed
    unpack=zlib.decompressobj(-15)
    raw=unpack.decompress(compressed,int(r['bytes'])+1)
    check(unpack.eof and not unpack.unconsumed_tail and not unpack.unused_data,'deflate')
    return raw


def recover(r,local=None):
    if local is None:data=partial(r)
    else:
        with open(local,'rb')as f:check(hash_file(f)==r['asset_sha256'],'archive hash')
        with zipfile.ZipFile(local)as f:
            found=[q for q in f.infolist()if q.filename==r['member']]
            entry=next(t for t in found if t.header_offset==int(r['header_offset']))
            check(entry.file_size==int(r['bytes']) and entry.CRC==int(r['crc']),'header checksum')
            data=f.read(entry)
    check(len(data)==int(r['bytes'])and zlib.crc32(data)==int(r['crc'])and
          hashlib.sha256(data).hexdigest()==r['sha256'],'movie checksum')
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sha256',help='Full movie digest in the index')
    parser.add_argument('--zip',type=Path,help='If provided, read the original archive locally')
    parser.add_argument('--new-file',type=Path,help='New output MP4. Omit for verification without saving.')
    a=parser.parse_args();rows=table()
    if not a.sha256:
        check(not a.new_file and not a.zip,'select a video first')
        print('index only',len(rows),'members, no archive downloaded')
    else:
        chosen=[r for r in rows if r['sha256']==a.sha256]
        check(len(chosen)==1,'unrecognized digest')
        b=recover(chosen[0],a.zip)
        if a.new_file:
            check(a.new_file.suffix.lower()=='.mp4','choose an MP4 path')
            with a.new_file.open('xb')as f:f.write(b)
        print(a.sha256,len(b),'bytes verified')
