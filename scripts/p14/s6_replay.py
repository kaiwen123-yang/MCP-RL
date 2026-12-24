"""Offline signal comparison on identical movement. Never feeds the live actor."""
import numpy as np
from .common import read,check,put,sha
from .s6_scene import Sensor,CHANNELS,aligned

def replay(path,parent):
    d=read(path/'pilot.json')
    e=read(path/'event06.json')
    if not d['packets']:return {}
    base=e['origin']
    with np.load(path/'motion.npz')as z:
        raw=z['physical']
        logged=z['force_estimate']
    with np.load(path/'visible.npz')as z:
        hist,prev=z['history'],z['initial_ctrl']
    mass=read(path.parent/'parent.json')['mass']*9.81
    source={}
    for profile in CHANNELS:
        engine=Sensor('pd9',profile,parent,base,hist)
        stamps=[]
        packets=[]
        j=0
        for tk in range(base,d['packets'][-1][0]+1):
            i=tk-base
            stamps.append(base-66+engine.stamps[-1])
            if tk==d['packets'][j][0]:
                foot=d['foot']
                if profile=='clean':
                    check(np.array_equal(engine.pd,logged[i]),'clean clock mismatch')
                pair=engine.pd[[foot,3-foot]].astype(float)/mass
                packets.append([tk,stamps[-1],tk-1,*pair])
                j+=1
            engine._push(raw[i,8:20],raw[i,26:38],raw[i,23:26],prev if not i else raw[i-1,38:50])
        check(len(packets)==len(d['packets']),'replay counts')
        al=aligned(packets,d['start'],np.array(stamps),base)
        if profile=='clean':check(al==e['source_alarm'],'alarm mismatch')
        source[profile]=dict(alarms=al,packets=packets,ages=[2*(p[0]-p[1])for p in packets],
           unique=len(set(p[1]for p in packets)),n=len(packets))
    return source

def timing(path):
    rec=read(path/'control.json')
    clock={}
    for name,m in rec['arms'].items():
        p=path/('run-'+name)
        doc=read(p/'pilot.json')
        valid=doc['packets']
        points={}
        for cut in (20,26,30):
            slots=[r for r in valid if (cut-2)<(r[0]*.002-doc['start'])*1e3<=cut]
            if not slots:continue
            k,to,arr,f0,f1=slots[-1]
            age=2*(k-to)
            points[cut]=dict(tick=k,sample=to,age=age,signal=[f0,f1],
                new=bool(to*.002>=doc['start']),post_loss=bool(m['actual']is not None and to*.002>m['actual']))
        clock[name]=points
    return clock
