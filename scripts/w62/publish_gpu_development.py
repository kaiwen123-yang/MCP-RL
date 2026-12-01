"""Upload immutable batches of measured E and C/F GPU originals directly from D57."""
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from w62 import release_volumes as volumes

BASE=Path('/root/autodl-tmp/MCP-RL-w62')
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
E=BASE.parent/'MCP-RL-w62-learning'
CF=BASE.parent/'MCP-RL-w62-gpu-projection'
P=BASE/REL/'operations/dedicated-gpu'
E_RAW=E/'work/w62/e-gpu-executed-response-v1'
E_OUT=E/REL/'learning/w62-e-b0-execution-v1/runs/93c793039076/gpu-executed-response'
C_RAW=CF/'work/w62/gpu-projection'
C_OUT=CF/REL/'gpu-projection'
DEPOT=BASE/'work/w62/dedicated-gpu'
RUN=BASE/'work/w62/w62-f16-world-response-v4'


def read(p):return json.loads(p.read_bytes())


def copy_json(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix('.pending');shutil.copyfile(src,tmp);tmp.replace(dst)


def save(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def add_member(archive,name,data,compressed=True):
    info=zipfile.ZipInfo(name,(2026,12,1,0,0,0))
    info.external_attr=0o100644<<16
    archive.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED,compresslevel=1)


def send(label,files,metadata):
    rec=P/'delivery'/(label+'.json')
    if rec.is_file():return False
    with tempfile.TemporaryDirectory(dir=DEPOT) as tmp:
        archive=Path(tmp)/(label+'.zip');entries=[]
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            for member,p in sorted(files.items()):
                data=p.read_bytes()
                entries.append(dict(member=member,sha256=hashlib.sha256(data).hexdigest(),size=len(data)))
                add_member(z,member,data,p.suffix!='.npz')
            add_member(z,'originals-manifest.json',json.dumps(dict(metadata=metadata,entries=entries),sort_keys=True).encode())
        asset=volumes.publish_file(archive)
        save(rec,dict(status='verified',label=label,release=asset.get('release'),assets=[asset],original_file_count=len(entries),
              metadata=metadata,originals_retained=True,verified_at=datetime.now().astimezone().isoformat()))
    return True


def deliver_e():
    changed=False
    if (E_OUT/'registration.json').is_file():copy_json(E_OUT/'registration.json',P/'E/registration.json')
    for s in sorted((E_OUT/'stages').glob('*')):
        outcome=s/'measured-outcome.json'; canonical=s/'canonical-state-control.json'
        if not outcome.exists() or not canonical.exists():continue
        label='w62-dedicated-E-response-'+s.name
        if (P/'delivery'/(label+'.json')).exists():continue
        raw=E_RAW/'stages'/s.name
        data=read(outcome);caps=read(raw/'dataset.json')['caps']
        files={'scores/'+q.name:q for q in (outcome,canonical)}
        files.update({'fit/'+q.relative_to(raw).as_posix():q for q in raw.rglob('*') if q.is_file() and not q.name.endswith('.log')})
        # Store each measured source slice once across this sequence, with exact recovery URLs in preceding receipts.
        previous=set();references=[]
        for f in sorted((P/'delivery').glob('w62-dedicated-E-response-*.json')):
            a=read(f);previous.update(a['metadata'].get('ingest_slices',[]));references.append(a['assets'][0]['url'])
        new=[]
        for head,n in caps.items():
            for i in range(n):
                stem=f'{head}/v{i:03d}'
                if stem in previous:continue
                new.append(stem)
                for q in sorted((E_RAW/'data'/head).glob(f'v{i:03d}.*')):files['ingest/'+q.relative_to(E_RAW/'data').as_posix()]=q
        changed|=send(label,files,dict(source=data['source'],stage=s.name,new_physics=0,formal_updates=0,real_events=data['actual_unique_physical_acquisition_rows'],
            measured_anchors=data['actual_signed_anchors'],ingest_slices=new,earlier_source_assets=references))
        copy_json(outcome,P/'E'/s.name/'measured-outcome.json');copy_json(canonical,P/'E'/s.name/'canonical-state-control.json')
    return changed


def deliver_additional():
    changed=False
    for path in sorted((E_OUT/'large-support').glob('*/*.json')):
        stage,seed=path.parent.name,path.stem
        label=f'w62-dedicated-E-large-{stage}-{seed}'
        if (P/'delivery'/(label+'.json')).exists():continue
        d=read(path);files={'comparison.json':path,'registered-study.json':E/'experiments/terrain_memory/w62/learning/dedicated-large-folds.json'}
        raw=E_RAW/'large-support'/stage/seed
        if raw.is_dir():
            files.update({'fit/'+q.name:q for q in raw.iterdir() if q.is_file()})
        changed|=send(label,files,dict(node=stage,held_seed=seed,status=d['status'],extra_physics=0,formal_updates=0))
        copy_json(path,P/'E/large-support'/stage/path.name)
    control=BASE.parent/'MCP-RL-w62-control'
    c=control/REL/'control/performance'
    p=c/'M1-recorded-cpu.json'
    label='w62-dedicated-D-observer-and-QP-witnesses'
    if p.exists() and (c/'native-certificate-devices.json').exists() and not (P/'delivery'/(label+'.json')).exists():
        m=read(p)
        if len(m['cases'])==len(m['registered_sources']):
            files={q.name:q for q in c.glob('*.json')}
            build=control/'work/w62/control-performance/m1-build'
            files.update({'build/'+q.name:q for q in build.iterdir() if q.is_file()})
            files.update({'sources/'+q.name:q for q in (control/'scripts/w62/performance').glob('*') if q.is_file()})
            changed|=send(label,files,dict(profile='complete saved D observer streams and original hard-constraint witnesses',new_physics=0,used_training=0))
            copy_json(p,P/'D/M1-recorded-cpu.json');copy_json(c/'native-certificate-devices.json',P/'D/native-certificate-devices.json')
    wide=c/'wide-material-GPU.json'
    wide_label='w62-dedicated-D-observed-26-stream-physics-packets'
    if wide.is_file() and not (P/'delivery'/(wide_label+'.json')).exists():
        row=read(wide);records=row['rows']
        if len(records) and records[-1]['distinct_streams']==row['len_distinct_collected'] and all(x['CPU_replay_exact'] for x in records):
            raw=control/'work/w62/control-performance/wide-m1'
            sources={'wide-material-GPU.json':wide,'source/wide_observer.py':control/'scripts/w62/performance/wide_observer.py'}
            sources.update({'captures/'+q.name:q for q in raw.iterdir() if q.is_file()})
            changed|=send(wide_label,sources,dict(unique_original_streams=row['len_distinct_collected'],widths=[x['distinct_streams'] for x in records],
                scope='Real observed 5kHz substeps from closed science, independent FP64 material publications, zero new physics.'))
            copy_json(wide,P/'D/wide-material-GPU.json')
    return changed


def deliver_cf():
    finished=list((C_RAW/'sweeps').glob('*.json'))
    groups={}
    for p in finished:
        d=read(p);arm,seed,run=d['key'].split('/');phase,index=run.rsplit('-',1)
        label='w62-dedicated-CF-'+('development' if phase=='development' else 'round-'+index)
        groups.setdefault(label,[]).append(p)
    changed=False;terminal=(RUN/'dispatch-complete.json').exists()
    for label,paths in sorted(groups.items()):
        needed=4 if label.endswith('development') else 12
        if terminal:
            stage='development-*' if label.endswith('development') else 'train-'+label.rsplit('-',1)[1]
            needed=sum(read(q).get('status')=='complete' for q in RUN.glob('*/*/'+stage+'/outcome.json'))
        if len(paths)!=needed or (P/'delivery'/(label+'.json')).exists():continue
        files={};grid=0
        for p in paths:
            key=p.stem
            for n,q in [('response',p),('source',C_RAW/'manifests'/p.name),('packets',C_RAW/'packets'/(key+'.npz'))]:
                if q.is_file():files[n+'/'+q.name]=q
            grid+=sum(x['attempted_programs'] for x in read(p).get('sweeps',[]))
        for key in ('matched-device-comparison.json',):
            q=C_OUT/key
            if q.is_file():files[key]=q
        changed|=send(label,files,dict(git_scientific_source='1c30f0ea47bf5cd56104509585f8e1541ca6df43',physical_fork_pairs=len(paths),attempted_programs=grid,new_physics=0))
    if (C_OUT/'measured-grid.json').exists():
        copy_json(C_OUT/'measured-grid.json',P/'CF/measured-grid.json')
        copy_json(C_OUT/'matched-device-comparison.json',P/'CF/matched-device-comparison.json')
    return changed


def commit():
    rel=P.relative_to(BASE).as_posix()
    if subprocess.run(['git','-C',str(BASE),'status','--porcelain','--',rel],text=True,stdout=subprocess.PIPE,check=True).stdout:
        subprocess.run(['git','-C',str(BASE),'add','--',rel],check=True)
        subprocess.run(['git','-C',str(BASE),'commit','--only','-qm','Publish measured dedicated-GPU stages and verified native originals','--',rel],check=True)


def main():
    (P/'delivery').mkdir(exist_ok=True,parents=True)
    with (DEPOT/'gpu-delivery.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        implementation_at_start=Path(__file__).stat().st_mtime_ns
        while True:
            try:
                e=deliver_e()
                if e:commit()
                c=deliver_cf(); extra=deliver_additional()
                if e or c or extra or not (DEPOT/'first-gpu-delivery.json').exists():
                    commit();save(DEPOT/'first-gpu-delivery.json',dict(at=datetime.now().astimezone().isoformat()))
            except volumes.TransportFailure as err:
                print('GitHub transfer pending',err,flush=True)
            if Path(__file__).stat().st_mtime_ns!=implementation_at_start:
                os.execv(sys.executable,[sys.executable,'-u','-m','w62.publish_gpu_development'])
            project=BASE.parent/'MCP-RL-w62-publish'/REL/'index.json'
            if project.is_file() and read(project).get('settlement',{}).get('can_finish_project_publisher'):
                expected=list((E_OUT/'large-support').glob('*/*.json'))
                if all((P/'E/large-support'/p.parent.name/p.name).is_file() for p in expected):return
            time.sleep(40)


if __name__=='__main__':main()
