"""Prespecified paired experiments after K. Never inspect future force or contact in selection."""
from .common import *
from . import motion
from .j_scene import Control,Run,Terrain
from .i_native import assess
from .branches import paired,score
import numpy as np

FAMILIES=('N','T','NT','U')
PROFILES=('clean','delay','noise','wire')

def menu(stage,b):
    if stage.startswith('05'):
        for hidden in range(2):
            for move in range(4):yield hidden,b,move,'clean',0,False
    elif stage=='06':
        for hidden in range(2):
            for ch in PROFILES:yield hidden,b,'fixed',ch,0,False
    elif stage=='08':
        for delay in (0,-1,40):
            for mode in ('fixed','screen','feedback'):yield 1,'auto',mode,'clean',delay,bool(b)
    elif stage=='09':
        for front in (0,'auto'):
            for mode in ('fixed','read'):yield b,front,mode,'wire',-1,False
    elif stage=='10':
        for mode in ('fixed','reactive','table','joint'):yield 1,0 if mode=='fixed'else 'auto',mode,'wire',-1,False
    else:raise ValueError(stage)

def make(out,row,plan):
    stage,p,family,block,idx=row['args']
    def expanded(fn,**changes):
        changes['PHASES']={'dev':range(14000,16500)}
        return motion.scoped(fn,**changes)
    wide=motion.scoped(motion.specification,scoped=expanded)
    acquire=motion.scoped(motion.acquire,specification=wide)
    w,s,stamp=acquire(out,p,False)
    target,err,method,lower=plan['choice']
    speed=(lower,target)[block if stage=='10' else (idx//2)%2]
    picks=list(menu(stage,block))
    check(len(picks)==row['positions'],'menu')
    doc=dict(stage=stage,parent=p,family=family,block=block,index=idx,v=speed,method=method,arms=[],pairs=[])
    if not w:
        put(out/'control.json',dict(doc,reason=stamp['reason']))
        return dict(status='no_entry',physical=0,positions=len(picks),report_sha=sha(out/'control.json'))
    origin=w.ticks;duration=12 if stage=='10' else 6 if stage=='08'else 4
    bend=1 if (idx//4)%2 else -1
    for i,(hidden,front,mode,profile,delay,tight) in enumerate(picks):
        key=f'r{i}';slot=plan.get('front',1)if front=='auto'else front
        request=plan['preset'][str(slot)] if stage=='09' and mode=='fixed' else mode
        policy=Control(slot,request,plan.get('cut',26),delay,tight,idx%2,stage=='10')
        if mode in ('table','read'):policy.table=plan['table']
        if mode=='read':policy.pre=plan['preset'][str(slot)]
        zone=Terrain(hidden,family,(idx//2+idx%2)%4,.12)
        scene=Run(speed,'turn' if stage=='10' else 'straight',method=='cadence',policy,zone,700 if stage=='08' else 1050)
        put(out/'live.json',dict(phase=key,at=now(),completed=i,planned=len(picks)))
        r=motion.fork_one(w,dict(s,profile=profile),stamp,out,key,bend,500*duration,None,scene)
        root=out/('run-'+key)
        evt=read(root/'event.json')
        m=assess(root,r)
        step=evt['decisions'][0]if evt['decisions']else None
        m.update({k:r[k]for k in ('success','target_m','progress_m','ticks','ctrl_hash','trace_hash','stop','slip_m','work_J','steps_verified')})
        m.update(key=key,front=slot,mode=mode,hidden=hidden,profile=profile,delay=delay,tight=tight,
            selection=step,entered=bool(evt['entries']),effect=evt['applied'],depth_m=evt['peak_m'],
            decision_count=len(evt['decisions']),event_digest=sha(root/'event.json'))
        if stage=='08':m.update(score(root,r,dict(loss=0,trigger=evt['applied'],delta=evt['applied']),origin))
        doc['arms'].append(m)
        print(stage,p,i,r['stop'],r['success'],m['entered'],step['chosen']if step else None,flush=True)
    def compare(a,b,kind):
        x,y=doc['arms'][a],doc['arms'][b]
        clocks=[m['selection']['tick']*.002 for m in (x,y) if m['selection']]
        when=min(clocks) if clocks else None
        if kind=='hidden':when=y['effect']
        u=paired(out/('run-'+x['key']),out/('run-'+y['key']),when,origin,physical_event=kind=='hidden')
        doc['pairs'].append(dict(a=a,b=b,kind=kind,**u))
    if stage.startswith('05'):
        for z in (0,4):
            for j in range(1,4):compare(z,z+j,'move')
        for j in range(4):compare(j,j+4,'hidden')
    elif stage=='06':
        for j in range(4):compare(j,j+4,'hidden')
    elif stage=='08':
        for a in (0,3,6):
            compare(a,a+1,'screen');compare(a,a+2,'feedback')
    elif stage=='09':
        for a in (0,2):compare(a,a+1,'read')
    doc['entry']=sha(out/'entry-search.npz')
    doc['matched']=all(p['equal']for p in doc['pairs'])
    put(out/'control.json',doc)
    return dict(status='observed',physical=len(picks),positions=len(picks),report_sha=sha(out/'control.json'),
        completed=sum(a['steps_verified']for a in doc['arms']),matched=doc['matched'])
