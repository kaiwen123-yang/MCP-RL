"""Record the first real vector collector pair and its original completed policy update."""
import json,sys,time,hashlib
from pathlib import Path
from column_build import ROOT,W,digest
from register import E,POOL,read,save
import publish
RUN=ROOT/'work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01'
LEDGER=E.parent/'e61-hybrid-m1-01'
def main():
    report=E/'vector/full.json'
    while not report.exists():time.sleep(4)
    if not read(report).get('production_eligible'):return
    marker=POOL/'e-physics-execution-v2.json'
    while True:
        x=read(marker) if marker.exists() else {}
        runtime=x.get('role_runtimes',{}).get('training') or {}
        if runtime.get('name','').startswith('exact-vector-'):break
        time.sleep(3)
    dst=E/'vector/training-registration.json'
    if not dst.exists():
        save(dst,dict(runtime=runtime,selected_unix=x['registered_unix'],relative_v1_speed=x['full_pair_speed'],
                      comparison=str(report),comparison_sha256=digest(report)))
    folder=Path(runtime['driver']).parent
    publish.delivery('installed-vector',[('registration.json',dst),*[(f'frozen/{p.name}',p) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix in ('.so','.json','.py')]])
    while True:
        jobs=[read(p) for p in (POOL/'jobs').glob('w61-e61-hybrid-m1-01-*-train-v*.json')]
        selected=[r for r in jobs if r.get('started') and (r.get('material_execution') or {}).get('name')==runtime['name'] and r['command'][-1]=='train']
        if selected:break
        time.sleep(3)
    first=min(selected,key=lambda r:r['started']);method,seed,version=first['command'][-4:-1];head=method.lower()+'-s'+seed;v=int(version)
    cases={}
    for case in ('A','B'):
        raw=RUN/head/f'train-{v:03d}-{case}'/f'e61-hybrid-m1-01-{head}-train-v{v:03d}-{case}-e000'
        live=raw/'live.json';binding=raw/'cpu-implementation.json'
        while not (live.is_file() and binding.is_file() and read(live).get('observed',0)>0):
            if (raw/'result.json').exists():break
            time.sleep(2)
        phys=read(live) if live.exists() else read(raw/'result.json')
        impl=read(binding)
        if impl['physics_sha256']!=runtime['physics_sha256'] or impl['sha256']!=runtime['binary_sha256']:raise ValueError('Formal process uses different material or world operation')
        pid=phys.get('pid');maps=Path('/proc')/str(pid)/'maps'
        mapped=any(line.endswith(' '+runtime['binary']) for line in maps.read_text().splitlines()) if maps.exists() else None
        if mapped is False:raise ValueError('Live process is missing its frozen binary')
        cases[case]=dict(original=str(raw),actor_sha=read(raw/'identity.json')['actor_sha'],pid=pid,mapped=mapped,
                         observed=phys['observed'],physical_s=phys['physical_s'],worker_count=impl['column_workers'],physics_sha256=impl['physics_sha256'])
    path=E/'vector/first-production.json'
    save(path,dict(job=first['job'],method=method,head=head,version=v,slots=first['slots'],started=first['started'],
        actual_cases=cases,checkpoint_sha256=digest(RUN/head/f'policy-{v:03d}.pt'),within_pair_recovery=bool(first.get('within_pair_continuation'))))
    publish.commit([path,dst,E/'selected-physics.json'],'Record live W61 vector physics in both real collectors')
    print(first['job'],cases,flush=True)
    jobfile=POOL/'jobs'/(first['job']+'.json')
    while (done:=read(jobfile))['state']!='ended':time.sleep(4)
    canonical=LEDGER/head/f'train-{v:03d}.json'
    r=read(canonical) if canonical.exists() else {}
    end=dict(status=r.get('status','no_update'),job=first['job'],started=first['started'],ended=done['ended'],exit=done['exit_code'],
             receipt=str(canonical),receipt_sha256=digest(canonical) if canonical.exists() else None)
    if r.get('status')=='updated':
        ids=read(RUN/head/f'used-{v:03d}.json')['event_ids']
        if len(ids)!=256 or len(set(ids))!=len(ids) or hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=r['data_hash']:raise ValueError('Original update did not use its 256 distinct events')
        end.update(distinct_real_used=256,head_used=r['used'],data_hash=r['data_hash'],checkpoint_sha256=r['updated_checkpoint_sha256'])
    dest=E/'vector/first-production-update.json';save(dest,end);publish.commit([dest],'Record the measured outcome of the first vector-physics policy update')
if __name__=='__main__':main()
