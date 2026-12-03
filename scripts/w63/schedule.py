"""Dispatch versioned scientific jobs under the existing D57 kernel leases."""
import argparse
from collections import Counter
from datetime import datetime
import fcntl
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from w61.lease import current_capacity, POOL
ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'work/w63'
ENV_PY=Path('/root/autodl-tmp/MCP-RL/work/envs/d57/bin/python')
FLAGS=dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
TZ=ZoneInfo('Asia/Shanghai')

def now():
    return datetime.now(TZ).isoformat(timespec='seconds')

def read(path):
    return json.loads(path.read_text())

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()

def snapshot(rev):
    path=WORK/'sources'/rev[:12]
    if not (path/'.git').exists():
        git('worktree','add','--quiet','--no-checkout','--detach',str(path),rev)
        git('-C',str(path),'sparse-checkout','set','--cone','scripts','src','experiments','patches','docs/research/20261203-w62-review')
        git('-C',str(path),'checkout','--quiet','--detach',rev)
    for name in ['envs','upstreams','assets','terrain-memory','w56-r60','w57-m','r11-frozen','w63']:
        target=path/'work'/name
        target.parent.mkdir(exist_ok=True)
        if not target.exists(): target.symlink_to(ROOT/'work'/name,target_is_directory=True)
    # Frozen pre-W63 result inputs are tracked in the base tree. New W63 raw outputs use work/w63.
    if not (path/'results').exists(): (path/'results').symlink_to(ROOT/'results',target_is_directory=True)
    return path

def register(args):
    rev=git('rev-parse',args.source or 'HEAD')
    runtime=snapshot(rev)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(runtime/n) for n in ('scripts','src','.')))
    code='import json,sys;from pathlib import Path;from '+args.module+' import jobs;print(json.dumps(jobs(Path.cwd())))'
    rows=json.loads(subprocess.check_output([str(ENV_PY),'-c',code],cwd=runtime,env=env,text=True))
    included=[]
    known={name for p in (WORK/'manifests').glob('*.json') for name in read(p)['ids']}
    for row in rows:
        name=row['id']
        if args.prefix and not any(name.startswith(k) for k in args.prefix): continue
        if args.skip and any(name.startswith(k) for k in args.skip):continue
        entry=dict(row,source_commit=rev,runtime=str(runtime),registered=now(),**FLAGS)
        if name in known:
            if not args.repin_unissued:continue
            if (WORK/'state'/(name+'.json')).exists():raise ValueError('Already issued, cannot amend '+name)
            entry['amends_previously_unissued_definition']=True
        for i,a in enumerate(entry['argv']):
            if a==sys.executable:entry['argv'][i]=str(ENV_PY)
        included.append(entry)
    if included:
        label=str(time.time_ns())
        save(WORK/'manifests'/(label+'.json'),dict(jobs=included,ids=[r['id'] for r in included]))
    print('Registered',len(included),'at',rev,flush=True)

def run():
    (WORK/'state').mkdir(exist_ok=True)
    lock=(WORK/'scheduler.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    processes={}; entries={};seen=set(); state={p.stem:read(p) for p in (WORK/'state').glob('*.json')}
    width=min(22,current_capacity())
    tick=time.monotonic(); prev={};sample_at=time.time(); trial=None; windows=[]
    if (WORK/'pool.json').exists():width=min(current_capacity(),read(WORK/'pool.json')['width'])
    def clock_totals():
        out={}
        for path in list((WORK/'jobs').glob('w63-b-*/*/live.json'))+list((WORK/'d-original').glob('*/raw/*/live.json')):
            row=read(path);v=row.get('physical_s',row.get('physical_time_s'))
            if v is not None:out[str(path)]=float(v)
        return out
    prev=clock_totals()
    while True:
        for p in sorted((WORK/'manifests').glob('*.json')):
            if p.name not in seen:
                entries.update({r['id']:r for r in read(p)['jobs']})
                seen.add(p.name)
        for name,r in list(state.items()):
            if r['state']!='submitted':continue
            wrapper=processes.get(name)
            lease=POOL/'jobs'/('w63-'+name+'.json')
            if wrapper and wrapper.poll() is None:continue
            if not wrapper and Path('/proc',str(r['owner_pid'])).is_dir() and (not lease.exists() or read(lease)['state']!='ended'):continue
            rc=wrapper.returncode if wrapper else read(lease).get('exit_code') if lease.exists() else None
            receipt=WORK/'jobs'/name/'receipt.json'
            valid=rc==0 and receipt.exists()
            r.update(state='closed' if valid else 'technical_interruption',closed=now(),exit_code=rc,closed_unix=time.time())
            save(WORK/'state'/(name+'.json'),r)
            print(now(),r['state'],name,rc,flush=True)
        hold_file=WORK/'held-sources.json'
        held=read(hold_file) if hold_file.exists() else {}
        def paused(n,r):
            return any(n.startswith(h['prefix']) and r['source_commit'].startswith(h['source']) for h in held.get('held',[]))
        def terminal(n):
            return state.get(n,{}).get('state') in ('closed','technical_interruption','unrun_predecessor')
        def ready(n):
            st=state.get(n,{})
            if st.get('state')!='closed':return False
            if n in ('registration-frozen','E-interface-ready','F-interface-ready'):
                return read(WORK/'jobs'/n/'receipt.json').get('released',False)
            return True
        for n,r in entries.items():
            if n in state:continue
            if paused(n,r):
                state[n]=dict(id=n,source_commit=r['source_commit'],state='unrun_predecessor',
                              blocked_by=['superseded_before_dispatch'],closed=now(),closed_unix=time.time(),**FLAGS)
                save(WORK/'state'/(n+'.json'),state[n])
                continue
            invalid=[d for d in r.get('deps',[]) if terminal(d) and not ready(d)]
            if invalid:
                record=dict(id=n,source_commit=r['source_commit'],state='unrun_predecessor',
                            blocked_by=invalid,closed=now(),closed_unix=time.time(),**FLAGS)
                state[n]=record;save(WORK/'state'/(n+'.json'),record)
        active=sum(entries[k]['slots'] for k,v in state.items() if k in entries and v['state']=='submitted')
        def c_ready():
            from w63.registration import c_evidence,C_IDS
            return bool(c_evidence()) or all(terminal('c-clock-'+n[-2:]) for n in C_IDS)
        waiting=[r for n,r in entries.items() if n not in state and not paused(n,r)
                 and all(ready(d) for d in r.get('deps',[]))
                 and (not r.get('wait_for_C_path') or c_ready())
                 and all(terminal(d) for d in r.get('after_terminal',[]))
                 and (not r.get('any_deps') or any(ready(d) for d in r['any_deps']))]
        # Round-robin at the level of admitted research families, not the ordering of a matrix.
        def family(row):
            return (row.get('lane') or row['id'].split('-')[0]).upper()
        submitted=[entries[k] for k,v in state.items() if k in entries and v['state']=='submitted']
        demand=Counter(family(row) for row in submitted)
        pending_families=set()
        occupied=0
        for row in submitted:
            lease=POOL/'jobs'/('w63-'+row['id']+'.json')
            if lease.exists() and read(lease)['state']=='running':
                occupied+=row['slots']
            else:
                pending_families.add(family(row))
        # Keep the normal submission width. If one family's waiters fill it while
        # physical slots are idle, let each other ready family place one request.
        # The shared kernel lease still decides disk, CPU, RAM and actual slot admission.
        offered=0
        while waiting:
            fits=[r for r in waiting if r['slots']<=width-active or
                  (family(r) not in pending_families and occupied+offered+r['slots']<=width)]
            if not fits:break
            row=min(fits,key=lambda r:(demand[family(r)],0 if r['id'] in ('c-three-actions-00','E-reward-development-A','d2-original-matrix-numerics') else 1))
            waiting.remove(row);n=row['id'];runtime=Path(row['runtime'])
            pending_families.add(family(row));offered+=row['slots']
            cmd=[str(ENV_PY),str(ROOT/'scripts/w61/lease.py'),'--runtime',str(runtime),'--job','w63-'+n,'--slots',str(row['slots']),
                 '--cores',str(row.get('cores',row['slots'])),'--ram-gib',str(row.get('ram_gib',2.5*row['slots'])),
                 '--gpu-mib',str(row.get('gpu_mib',1400 if n.startswith(('EF','c-')) else 0)),
                 '--scratch-gib',str(row.get('scratch_gib',3)), '--',*row['argv']]
            folder=WORK/'jobs'/n;folder.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(runtime/'scripts'),str(runtime/'src'),str(runtime),str(runtime/'work/upstreams/mujoco_mpc/python')]),
                     W63_JOB=n,W63_JOB_DIR=str(folder),W63_SOURCE_COMMIT=row['source_commit'],PYTHONUNBUFFERED='1')
            with (folder/'runner.log').open('ab') as log:
                child=subprocess.Popen(cmd,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes[n]=child
            state[n]=dict(id=n,source_commit=row['source_commit'],state='submitted',owner_pid=child.pid,submitted=now(),**FLAGS)
            save(WORK/'state'/(n+'.json'),state[n]);active+=row['slots'];demand[family(row)]+=1
        if time.monotonic()-tick>=30 or not (WORK/'pool.json').exists():
            tick=time.monotonic()
            pool=read(Path('/root/autodl-tmp/MCP-RL-w62/work/w62/pool/state.json'))
            resources=pool['resources'];limit=current_capacity();stamp=time.time()
            closed=Counter()
            for name,r in state.items():
                if r['state']=='closed' and r.get('closed_unix',0)>sample_at:
                    closed[entries[name].get('lane') or name.split('-')[0]]+=1
            if stamp-sample_at>=120:
                physical=clock_totals()
                rate=sum(max(0,x-prev.get(k,0.)) for k,x in physical.items())/(stamp-sample_at)
                prev=physical
                sample=dict(physical_s_per_wall_s=rate,width=width,elapsed=stamp-sample_at,closed=dict(closed),actual_slots=len(pool['slots']),eligible=len(waiting))
                windows.append(sample)
                with (WORK/'throughput.jsonl').open('a') as log: print(json.dumps(dict(sample,at=now())),file=log)
                pressure=resources['available_ram_gib']<7 or resources['io_pressure_pct']>15 or resources['total_cpu_cores']>24
                if pressure:
                    width=max(2,min(width-2,limit));trial=None
                elif trial is not None and (closed or rate) and sample['actual_slots']>=width-1:
                    old_width,old_rates,old_rate=trial
                    comparable=[(closed[k]/sample['elapsed'])/v for k,v in old_rates.items() if closed[k]>=2 and v>0]
                    if (comparable and sum(comparable)/len(comparable)<.97) or (not comparable and old_rate and rate < .97*old_rate):width=old_width
                    trial=None
                elif waiting and (closed or rate) and sample['actual_slots']>=width-1 and width<limit:
                    rates={k:v/sample['elapsed'] for k,v in closed.items() if v>=2}
                    if rates or rate:trial=(width,rates,rate);width=min(width+2,limit)
                sample_at=stamp
            save(WORK/'pool.json',dict(at=now(),width=width,lease_source_at=pool['at'],resources=resources,shared_locked_slots=pool['slots'],
                 total_registered=len(entries),states=dict(Counter(r['state'] for r in state.values())),
                 dependency_pending=len(entries)-len(state)-len(waiting),eligible=len(waiting),**FLAGS))
        time.sleep(3)

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    s=sub.add_parser('register');s.add_argument('module');s.add_argument('--prefix',nargs='*');s.add_argument('--repin-unissued',action='store_true');s.add_argument('--source');s.add_argument('--skip',nargs='*')
    sub.add_parser('run')
    args=p.parse_args()
    register(args) if args.action=='register' else run()
