"""Transfer only finished W61 rendering comparison movies to the existing user H volume."""
from pathlib import Path
import hashlib,io,json,os,stat,sys,tarfile,time
from column_build import ROOT,W,digest
from register import E,read,save
GROUPS=('video','video-isolated','video-common-rgb','video-cq')
MANIFEST=W/'cold-media-manifest.json';FINAL=E/'h-retired-media.json';LEDGER=W/'cold-retired.jsonl'
def pathname(rel):
    p=W/rel
    if not rel.parts or rel.parts[0] not in GROUPS or p.suffix!='.mp4' or p.is_symlink() or p.resolve()!=p or '..' in rel.parts:
        raise ValueError('Outside closed render comparison scope')
    return p
def info(p):
    st=p.stat()
    if not stat.S_ISREG(st.st_mode):raise ValueError('Not a regular product')
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
def prepare():
    if MANIFEST.exists():return read(MANIFEST)
    if read(E/'release-media.json')['status']!='verified' or not (E/'production-media-proof.json').is_file():raise ValueError('Media transfer/deployment still active')
    if not (W/'video-cq-results.json').exists() or not (W/'video-isolated.json').exists():raise ValueError('Measurements incomplete')
    rows=[]
    for group in GROUPS:
        for p in sorted((W/group).rglob('*.mp4')):
            rel=p.relative_to(W);p=pathname(rel)
            rows.append(dict(relative=str(rel),sha256=digest(p),identity=info(p)))
    if not rows:raise ValueError('No finished comparison movies')
    m=dict(root=str(W),product='w61-e-execution-speed-v2-cold-render-originals',files=rows,critical_release=str(E/'release-media.json'),
           retained='Source robot trajectories, training and frozen workers, their official videos, measurement indexes and all launchers remain on D57')
    save(MANIFEST,m);return m
def stream():
    m=prepare();entries={}
    for r in m['files']:entries.setdefault(r['sha256'],r)
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tar:
        data=MANIFEST.read_bytes();t=tarfile.TarInfo('manifest.json');t.size=len(data);tar.addfile(t,io.BytesIO(data))
        for sha,r in entries.items():
            p=pathname(Path(r['relative']))
            if info(p)!=r['identity'] or digest(p)!=sha:raise ValueError('Closed source identity changed before transfer')
            with p.open('rb') as f:
                t=tarfile.TarInfo('objects/'+sha);t.size=p.stat().st_size;tar.addfile(t,f)
def retire():
    evidence=json.load(sys.stdin);m=prepare()
    if (evidence['source_manifest_sha256']!=digest(MANIFEST) or evidence['volume_serial']!='6063F4DA' or
        evidence['readback_objects']!=len({r['sha256'] for r in m['files']}) or not evidence['all_original_hashes_read_back']):
        raise ValueError('H volume or full content receipt differs')
    if FINAL.exists():print(json.dumps(read(FINAL)));return
    opened=set()
    for fd in Path('/proc').glob('[0-9]*/fd/*'):
        try:fs=fd.stat()
        except OSError:continue
        opened.add((fs.st_dev,fs.st_ino))
    ledger=LEDGER;retired={}
    if ledger.exists():
        retired={r['relative']:r for line in ledger.read_text().splitlines() if line for r in [json.loads(line)]}
    for r in m['files']:
        p=pathname(Path(r['relative']))
        if r['relative'] in retired and not p.exists():continue
        if info(p)!=r['identity'] or digest(p)!=r['sha256'] or tuple(r['identity'][:2]) in opened:
            raise ValueError('Closed movie changed or is open: '+r['relative'])
    for r in m['files']:
        if r['relative'] in retired:continue
        p=pathname(Path(r['relative']));st=p.lstat()
        if info(p)!=r['identity']:raise ValueError('Movie identity changed at retirement')
        data=dict(relative=r['relative'],sha256=r['sha256'],freed_bytes=st.st_blocks*512 if st.st_nlink==1 else 0)
        p.unlink()
        with ledger.open('a') as f:f.write(json.dumps(data)+'\n');f.flush();os.fsync(f.fileno())
        retired[r['relative']]=data
    final=dict(**evidence,source_manifest=str(MANIFEST),retired_files=len(retired),logical_bytes=sum(r['identity'][2] for r in m['files']),
               freed_bytes=sum(r['freed_bytes'] for r in retired.values()),shanghai=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    save(FINAL,final);print(json.dumps(final))
if __name__=='__main__':
    if sys.argv[1]=='stream':stream()
    elif sys.argv[1]=='retire':retire()
    else:
        m=prepare();print(json.dumps(dict(manifest_sha256=digest(MANIFEST),files=len(m['files']),logical_bytes=sum(r['identity'][2] for r in m['files']))))
