"""V4 after a prespecified residual filter. Preserve and compare original rows."""
from .common import *
from . import s,v4
import numpy as np
from pathlib import Path
LABEL='P14V5'
D=W/LABEL
PREFIX='P04-dev-PX14V5-'
PLAN=ROOT/'experiments/terrain_memory/p14/v5-protocol.json'
REG=PLAN.with_name('v5.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/polishedV5/v5_trot.so'
END=PREFIX+'summary'
SRC=BASE/('MCP-RL-p04-'+CFG['V4'][:12])/'work/p04'
TOL=1.e-5
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in v4.x2.TEST:add(rows,job(i),'control',['precision',i],25,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),V4=CFG['V4'],V4_ledger=sha(v4.REG),lib=sha(LIB),precision=sha(ROOT/'scripts/p14/v5_boundary.hpp'))
def verify(q):check(all(q[k]==v for k,v in binding().items()),'V5 precision source')
def await_inputs(report):
    b=read(SRC/v4.LABEL/'boundary.json')
    check(b['source']==CFG['V4']and report['V4_ledger']==b['registry'],'V4 ownership')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    f=read(SRC/v4.LABEL/'latest.json')
    z=read(BASE/('MCP-RL-p04-'+CFG['Z4'][:12])/'work/p04/P14Z4/latest.json')
    if r['kind']=='summary':return (SRC/v4.LABEL/'complete.json').is_file()
    i=r['args'][1]
    return len(active)+len(f.get('active',[]))+len(z.get('active',[]))<int(os.getenv('P14_CPU_WORKERS','12'))and (
         (SRC/v4.LABEL/'accepted'/(v4.job(i)+'.json')).is_file()or(SRC/v4.LABEL/'complete.json').is_file())
def parent(i):
    return v4.j2.signed(SRC,CFG['V4'],v4.job(i))
def selected(rows,i):
    wet=[r for r in rows if r['model']==2 and r['cohort']=='yielding']
    invalid=[r for r in wet if r['rate_error']>TOL]
    stable=[r for r in wet if r['rate_error']<=TOL]
    check(len(wet)==24 and len(stable)>0 and all(not r['borrowed']for r in wet),'V5 scope')
    return [stable[i%len(stable)],*invalid]
def physical(out,i):
    old=parent(i);high=selected(old['arms'],i)
    prior,run=v4.setup(i,LIB)
    rows=[]
    for j,r in enumerate(high):
        f=SRC/v4.job(i)/(r['key']+'.npz')
        check(sha(f)==r['trajectory_sha256'],'prior trace digest')
        put(out/'live.json',dict(phase=r['key'],at=now(),completed=j,planned=len(high)))
        a,tr,e,ref,g=run(r['scene'],r['variant'],2)
        with np.load(f)as oldfile:
            hist=oldfile['plant']
            boundary=np.flatnonzero(np.maximum(hist[:,4],hist[:,8])>TOL)
            if not j:
                check(not len(boundary) and e[-1,190]==0 and r['ctrl_hash']==a['ctrl_hash'] and
                      r['stop']==a['stop'] and r['ticks']==a['ticks']and r['rate_error']==a['rate_error'],'sentinel')
                witness=dict(key=r['key'],ctrl_hash=a['ctrl_hash'],error=a['rate_error'])
                continue
            check(len(boundary)>0,'original trigger')
            tick=int(boundary[0]);cmd=oldfile['command']
            check(np.array_equal(cmd[:tick],tr[:tick,37:49]),'effect before numerical change')
            n=min(len(cmd),len(tr));diff=np.flatnonzero(np.any(cmd[:n]!=tr[:n,37:49],axis=1))
        a.update(cohort=r['cohort'],old_error=r['rate_error'],old_key=r['key'],key=r['key']+'_checked',
            old_sha=r['trajectory_sha256'],old_good=r['qualified'],old_command=r['ctrl_hash'],borrowed=False,
            first_exceedance=tick,first_command=int(diff[0])if len(diff)else None,
            extra_iterations=int(e[-1,190]),saw=a['patch_tick']>=0)
        if a['ctrl_hash']==r['ctrl_hash']:
            # Keep compact new solver diagnostics, not another copy of an identical command stream.
            file=out/(a['key']+'.npz')
            np.savez_compressed(file,plant=e[:,180:191],lifts=g)
            a['motion_from_original']=True
        else:
            file=out/(a['key']+'.npz')
            np.savez_compressed(file,command=tr[:,37:49],state=tr[::5,:37],stride=5,ref=ref[::5],events=tr[:,73:88].astype('f4'),
                checks=tr[:,112:128].astype('f4'),plant=e[:,180:191],patch=e[:,36:61].astype('f4'),
                estimate=e[:,:12].astype('f4'),loads=e[:,12:16].astype('f4'),history=e[:,240:256].astype('f4'),lifts=g)
        a['trajectory_sha256']=sha(file)
        rows.append(a)
    return dict(parent=i,arms=rows,physical=len(high),identity=witness)
def summary(groups):
    new=[];source=v4.j2.signed(SRC,CFG['V4'],v4.END)
    delta=0;n=0
    for group in groups:
        i=group['parent'];base=parent(i)
        by={a['old_key']:a for a in group['arms']}
        for j,r in enumerate(base['arms']):
            if r['rate_error']<=TOL:continue
            a=by.pop(r['key']);check(a['old_sha']==r['trajectory_sha256'],'correspondence')
            check((r['scene'],r['variant'],r['model'])==(a['scene'],a['variant'],a['model']),'same parameter selection')
            delta+=int(a['qualified'])-int(r['qualified']);n+=1
            base['arms'][j]=a
        check(not by,'no extra selections')
        new.append(base)
    check(n==source['unverified'],'all failures revisited')
    return dict(sensitivity=v4.summarize(new),recomputed=n,old_max=source['max_error'],old_unverified=source['unverified'],
          identical_controls=len(groups),physical_retests=sum(g['physical']for g in groups),strict_shift=delta,formal=False)
def run(out,row,rev):
    if row['kind']=='summary':
        obj=summary([s.get(k)for k in row['needs']]);n=0
    else:
        obj=physical(out,row['args'][1]);n=obj['physical'];check(n<=row['positions'],'V5 cap')
    put(out/'data.json',obj)
    return dict(status='measured',physical=n,positions=row['positions'],digest=sha(out/'data.json'))
