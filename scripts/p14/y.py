"""Protected Y probe of mechanical opportunities and counterexamples."""
from pathlib import Path
from collections import Counter
import numpy as np
from .common import *
from . import n,n2,o,p,p2,p3,s,o_sim
LABEL='P14Y'
PREFIX='P04-dev-PX14Y-'
PLAN=ROOT/'experiments/terrain_memory/p14/y-protocol.json'
REG=PLAN.with_name("y.json")
SPEC=read(PLAN)
SCOPE=SPEC['scope']
D=W/LABEL
GATE=PREFIX+'gate'
END=PREFIX+'summary'
LIB=ROOT/'work/supportY/y_trot.so'
GPU=False
def job(i,r):return PREFIX+f"control-{i}-{r}"
def build():
    rows={}
    for i in range(16320,16328):
        for r in range(2):add(rows,job(i,r),"control",["develop",i,r],85,ram=1.5,disk=1)
    add(rows,GATE,'report',['gate'],0,list(rows),ram=1,disk=1)
    for i in range(16360,16368):
        add(rows,job(i,0),'control',['confirm',i,0],24,[GATE],ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(LIB),baseline=sha(o_sim.LIB),C=sha(ROOT/'scripts/p14/o_trot.cpp'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'Y seal')
def await_inputs(report):
    check(report['baseline']==read(p.OW/'P14O/boundary.json')['native'],'O original')
    for i in range(16320,16328):
        for k in [o.job('identity',i,0),o.job('surface',i,2)]:
            check(read(PUB/'complete'/(k+'.json'))['source']==SPEC['o'],'O source')
    for i in range(16360,16368):check(read(p.NW/n.job('entry',i)/'data.json')['entered'],'N entry')
def priority(r):return r['args']
def group(r):return r['args'][0]
def admit(row,active,tasks,rows):
    paths=(p.NW/n.LABEL,p.OW/o.LABEL,p3.P2W/p2.LABEL,p3.SW/s.LABEL,BASE/('MCP-RL-p04-'+SPEC['p3'][:12])/'work/p04/P14P3')
    other=sum(len(read(q/'latest.json').get('active',[]))for q in paths if (q/'latest.json').is_file())
    return len(active)+other<int(os.getenv('P14_CPU_WORKERS','15'))
def local(k):
    path,v=verified_job(k)
    check(path==W/k and v['source']==os.environ['P04_SHA'] and sha(path/'data.json')==v['digest'],'Y job')
    return read(path/'data.json')
def old(i,r):
    base=[]
    for k in [o.job('identity',i,0),o.job('surface',i,2)]:
        path,d=verified_job(k)
        check(path==p.OW/k and sha(path/'data.json')==d['digest'] and d['source']==SPEC['o'],'O prior')
        for a in read(path/'data.json')['arms']:
            name=a['variant']
            if a['route']==r and a['speed']==.9 and name in SPEC['worlds']:
                base.append(dict(a,bits=0,variant='M',source_O=k,qualified=p.loss(a)[0],utility=p.loss(a)[1],
                    stop_reached=bottom(a),scene=name))
    check(len(base)==len(SPEC['worlds']),'O table')
    return base
def bottom(a):
    params=o.PROTO['media'].get(a['terrain'])
    return bool(params and params[2]>0 and a['max_yield_m']>=params[2]-1.e-8)
def run_one(env,start,i,r,field,bits):
    obs=np.r_[s.parameters('reference')['obs'],float(bits),SPEC['args']]
    a,z,e,t=o_sim.run(env,start,i,.9,r,terrain=field,n=3600,map_params=o.PROTO['media'].get(field),
                       offset=.018 if (i//2)%2 else -.018,obs=obs,sense=0)
    # No candidate is allowed to apply a normal or shear request to a missing contact.
    check(np.all(z[:,88:100].reshape(-1,4,3)[z[:,80:84]==0]==0),'unsupported force')
    aa=e[:,192:196];bb=e[:,196:200];cc=e[:,200:204]
    a.update(variant='Y'+str(bits) if bits else 'M',bits=bits,scene=field,stop_reached=bottom(a),
             search_changes=int((abs(aa)>1.e-9).sum()),ramp_changes=int((bb>1.e-9).sum()),
             traction_changes=int((cc>1.e-5).sum())if bits&4 else 0,
             legacy_upward=int((e[:,208:212]>0).sum()),peak_seek_delta=float(np.max(np.abs(aa))),
             impulse_force_guard=int((z[:,74]>0).sum()),key=field+'_'+str(bits))
    a['qualified'],a['utility']=p.loss(a)
    return a,z,e,t
def physical(out,phase,i,r):
    env=o_sim.environment(LIB);start=o_sim.inputs(i);identity=None
    if phase=='develop':
        arms=old(i,r)
        field='grip16' if r else 'mild'
        a,z,e,t=run_one(env,start,i,r,field,0)
        orig=next(x for x in arms if x['scene']==field)
        identity=bool(orig['ctrl_hash']==a['ctrl_hash'] and orig['ticks']==a['ticks'] and orig['stop']==a['stop'] and orig['slip_m']==a['slip_m'])
        put(out/'replay.json',dict(match=identity,job=orig['source_O'],ref=orig['ctrl_hash'],actual=a))
        if not identity:return dict(arms=[],physical=1,identity=False)
        choices=range(1,8);count=1
    else:
        g=local(GATE);arms=[];count=0
        if not g['selected']:return dict(arms=[],physical=0,reason='no candidate')
        choices=[0,g['selected']]
    for field in SPEC['worlds']:
        for tag in choices:
            put(out/'live.json',dict(phase=f'{field}-{tag}',at=now(),completed=count,planned=85 if phase=='develop' else 24))
            a,z,e,t=run_one(env,start,i,r,field,tag)
            # Preserve per-tick change flags and full applied command sequence, state every 10 ms.
            path=out/(a['key']+'.npz')
            np.savez_compressed(path,command=z[:,37:49],state=z[::5,:37],ref=t[::5],stride=5,
                  checks=z[:,112:128].astype('f4'),patch=e[:,36:61].astype('f4'),events=z[:,73:88].astype('f4'),
                  response=e[:,192:224].astype('f4'),observer=e[:,:35].astype('f4'))
            a['trajectory_sha256']=sha(path)
            arms.append(a);count+=1
    return dict(arms=arms,identity=identity,physical=count)
def table(rows):
    t={}
    for a in rows:
        t.setdefault(str(a['bits'])+'/'+a['scene'],[]).append(a)
    out={}
    for k,g in sorted(t.items()):
        full=[a for a in g if not a['stop']]
        out[k]=dict(n=len(g),complete=len(full),success=sum(a['success']for a in g),qualified=sum(a['qualified']for a in g),
              reached_stop=sum(a['stop_reached']for a in g),utility=float(np.mean([a['utility']for a in g])),
              cause=dict(Counter(a['stop']or ('pass'if a['qualified']else 'tracking')for a in g)),
              medians={c:float(np.median([a[c]for a in full]))if full else None for c in ('rmse','slip_m','work_J','projection_Nms')})
    return out
def choose(jobs):
    rows=[a for v in jobs for a in v['arms']]
    match=sum(bool(v['identity'])for v in jobs)
    if match!=16:return dict(selected=None,identity=match)
    t=table(rows);summary={}
    for k in range(8):
        z=[x for x in rows if x['bits']==k]
        check(len(z)==192,'Y factorial')
        summary[k]=dict(sham=t[f'{k}/sham']['qualified'],anchor=t[f'{k}/grip32']['qualified']+t[f'{k}/firm']['qualified'],
            term=sum(x['stop']in ('joint_range','physical_fall/nonfoot')for x in z),
            qualified=sum(x['qualified']for x in z),success=sum(x['success']for x in z),utility=sum(x['utility']for x in z))
    b=summary[0]
    ok=[k for k,v in summary.items()if k and v['sham']==16 and v['anchor']>=b['anchor']-1 and v['term']<=b['term']]
    best=max(ok,key=lambda k:(summary[k]['qualified'],summary[k]['success'],summary[k]['utility'],-k))if ok else None
    return dict(selected=best,identity=match,totals=summary,groups=t,eligible=ok)
def run(out,row,rev):
    phase,*args=row['args'];nphys=0
    if phase=='gate':ans=choose([local(k)for k in row['needs']])
    elif phase=='summary':
        a=[v for i in range(16360,16368)for v in local(job(i,0))['arms']]
        ans=dict(development=local(GATE),confirmation=table(a),n=len(a),formal=False)
    else:
        ans=physical(out,phase,*args);nphys=ans['physical']
    put(out/'data.json',ans)
    return dict(positions=row['positions'],physical=nphys,status='measured' if nphys else 'review',digest=sha(out/'data.json'))
