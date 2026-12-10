"""Match the published TAR identities to the source bytes and decode each B1 movie on D57."""
from pathlib import Path
import json,subprocess as sp,tempfile,tarfile
from collections import Counter
from w63.next.registry import OUT,read,sha,ROOT,write,now
from w63.next.reconcile import api,prove,TMP
from w63.next.admit import RUN,SOURCE,name
from w63 import delivery
def run():
    live=api('releases/tags/s1-w63-next-b1-20261210')
    result=[];seen=set();frames=0;count=0;movies=[]
    delivery.WORK=RUN.parent
    with tempfile.TemporaryDirectory(dir=TMP) as td:
        for k,v in read(OUT/'b1-timing-admission.json')['evidence'].items():
            if not v['eligible']:continue
            job=name(k)
            stored=read(OUT/(job.removeprefix('next-')+'.json'))['delivery']
            assert stored['receipt_sha256']==sha(RUN/job/'receipt.json') and stored['source_commit']==SOURCE
            prove(stored['assets'],live)
            for tag in [job,'video-'+job]:
                src=delivery.originals(tag)
                files=[(p,n) for p,n in src if p.suffix.lower() in {'.json','.jsonl','.npz','.mp4','.xml','.log','.bin','.mjb','.csv'} and not p.is_symlink() and p.resolve().is_relative_to(RUN.parent)]
                pos=Counter();size={n:p.stat().st_size for p,n in files}
                for i,chunk in enumerate(delivery.volumes(files),1):
                    filename=f'{tag}-{SOURCE[:12]}-p{i:04d}.tar'
                    a=next(x for x in stored['assets'] if x['name']==filename)
                    tmp=Path(td)/filename;delivery.tarball(tmp,chunk,SOURCE,tag)
                    assert 'sha256:'+sha(tmp)==a['digest'] and tmp.stat().st_size==a['size']
                    with tarfile.open(tmp) as archive:
                        members=json.load(archive.extractfile('W63-members.json'))
                        assert members['job']==tag and members['source_commit']==SOURCE
                        for entry in members['members']:
                            n=entry['source'];assert pos[n]==entry['offset'] and entry['original_bytes']==size[n]
                            assert archive.getmember(entry['member']).size==entry['bytes'];pos[n]+=entry['bytes']
                    assert a['id'] not in seen;seen.add(a['id'])
                    result.append(dict(name=filename,id=a['id'],bytes=a['size'],digest=a['digest'],extents=len(chunk)))
                    tmp.unlink()
                assert dict(pos)==size
                count+=len(files)
            vid=read(RUN/('video-'+job)/'receipt.json')
            assert vid['parent_sha256']==stored['receipt_sha256']
            for m in vid['movies']:
                p=Path(m['path']);assert sha(p)==m['sha256']
                sp.run(['/usr/bin/ffmpeg','-v','error','-xerror','-threads','1','-i',str(p),'-f','null','-'],check=True)
                import numpy as np
                with np.load(m['pts_file']) as clock:
                    times=clock['physical_s'];pts=clock['ffprobe_pts_s']
                    assert len(times)==len(pts)==m['frame_count'] and np.all(np.diff(times)>0)
                    ix=[int(np.argmin(abs(times-t))) for t in (6.14,7.30,17.,25.,30.)]
                    movies.append(dict(job=job,history=m['history'],frames=m['frame_count'],sha256=m['sha256'],
                        inspected=[[n,float(pts[n]),float(times[n])] for n in ix]))
                    frames+=len(times)
    assert seen=={x['id'] for x in live['assets']}
    d=dict(verified_at=now(),release_id=live['id'],url=live['html_url'],asset_count=len(seen),bytes=sum(x['bytes'] for x in result),
        source_files=count,movies=movies,decoded_frames=frames,assets=result,
        method='Rebuilt deterministic TAR volumes directly from the retained source files. Compared bytes and SHA-256 with the uploaded GitHub assets and recorded IDs and URLs. Verified all split offsets, original lengths and coverage. Decoded the local sources of all videos. No remote payload copies retained.')
    write(TMP/'b1-release-check.json',d)
    print(now(),len(seen),d['bytes'],count,len(movies),frames,flush=True)
if __name__=='__main__':run()
