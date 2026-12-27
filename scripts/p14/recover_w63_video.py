"""Verify or recover one historical video volume. No write under the source tree by default."""
from pathlib import Path,PurePosixPath
import argparse,csv,hashlib,re,tarfile,tempfile,subprocess,json,shutil

ROOT=Path(__file__).resolve().parents[2]
INDEX=ROOT/'results/terrain_memory/p14/motion-20261227/history/w63-video-locations.csv'
FOLDERS={'MCP-RL-w63','MCP-RL-w63-auto-runtime','MCP-RL-w63-next-runtime','MCP-RL-w63-repair-runtime'}
REPO='kaiwen123-yang/MCP-RL'


def check(ok,name):
    if not ok:raise ValueError(name)


def hash_file(f):
    h=hashlib.sha256()
    for data in iter(lambda:f.read(1<<20),b''):h.update(data)
    return h.hexdigest()


def table():
    with INDEX.open(encoding='utf8',newline='')as stream:rows=list(csv.DictReader(stream))
    check(len(rows)==256 and len({t['relative']for t in rows})==256 and len({t['asset_id']for t in rows})==124,'index')
    for t in rows:
        p=PurePosixPath(t['relative'])
        check(len(p.parts)==6 and not p.is_absolute()and p.parts[0]in FOLDERS,'root')
        check(p.parts[1:4]==('work','w63','jobs')and p.parts[4]==t['job'],'episode')
        check(re.fullmatch('video-[A-Za-z0-9._-]+',p.parts[4]) and re.fullmatch(r'[A-Za-z0-9_-]+\.mp4',p.name),'video name')
        check(t['member']=='job/'+p.name and t['asset_id'].isdigit()and 0<int(t['archive_bytes'])<=67108864,'volume')
        check(all(re.fullmatch('[a-f0-9]{64}',t[k])for k in ('sha256','archive_sha256')),'digest')
    return rows


def recover(rows,directory,local=None):
    check(len(rows)>0 and len({(t['archive_bytes'],t['archive_sha256'],t['asset_id'])for t in rows})==1,'same volume')
    info=rows[0];size=int(info['archive_bytes'])
    target=Path(directory).resolve()
    check(not target.exists(),'choose a new destination')
    target.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent)as tmp:
        root=Path(tmp);volume=root/'original.tar';items=root/'items'
        if local:
            volume=Path(local)
        else:
            cmd=['gh','api','repos/'+REPO+'/releases/assets/'+info['asset_id'],'-H','Accept: application/octet-stream']
            with volume.open('xb')as f:
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE)
                try:
                    left=size
                    while left:
                        buf=proc.stdout.read(min(left,1<<20))
                        if not buf:break
                        f.write(buf);left-=len(buf)
                    check(left==0 and not proc.stdout.read(1)and proc.wait()==0,'volume download')
                finally:
                    if proc.poll() is None:proc.kill();proc.wait()
        check(volume.stat().st_size==size,'bytes')
        with volume.open('rb')as f:check(hash_file(f)==info['archive_sha256'],'volume digest')
        with tarfile.open(volume,'r:')as package:
            index=json.load(package.extractfile('W63-members.json'))
            check(index['job']==info['job'] and index['source_commit']==info['commit'],'commit')
            for t in rows:
                matches=[m for m in package if m.name==t['member']]
                check(len(matches)==1 and matches[0].isfile() and matches[0].size==int(t['bytes']),'member')
                path=items/t['relative']
                check(path.resolve().is_relative_to(items.resolve()),'destination')
                path.parent.mkdir(exist_ok=True,parents=True)
                with path.open('xb')as dest,package.extractfile(matches[0])as src:shutil.copyfileobj(src,dest)
                with path.open('rb')as check_file:check(hash_file(check_file)==t['sha256'],'video')
        check(not target.exists(),'would overwrite')
        items.rename(target)
    return len(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',type=int,help='GitHub release asset ID from the video index')
    parser.add_argument('--tar',type=Path,help='Use a previously retrieved original instead of gh')
    parser.add_argument('--new-directory',type=Path,help='Must not exist. Gets only verified movies from one volume.')
    args=parser.parse_args();rows=table()
    if args.asset is None:
        check(args.new_directory is None and args.tar is None,'supply --asset')
        print('index only',len(rows),'videos in 124 volumes, no data fetched')
    else:
        check(args.new_directory is not None,'supply --new-directory')
        n=recover([x for x in rows if int(x['asset_id'])==args.asset],args.new_directory,args.tar)
        print(n,'verified movies recovered')


if __name__=='__main__':main()
