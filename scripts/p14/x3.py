"""X3 adds the omitted always-on shear comparator with otherwise identical S2 estimation."""
from .common import *
from . import x2,y,s,o_sim as sim
import numpy as np
from pathlib import Path
LABEL='P14X3'
D=W/LABEL
PREFIX='P04-dev-PX14X3-'
PLAN=ROOT/'experiments/terrain_memory/p14/x3-protocol.json'
REG=PLAN.with_name("x3.json")
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
XW=BASE/('MCP-RL-p04-'+CFG['source'][:12])/'work/p04'
END=PREFIX+'summary'
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in range(16464,16488,3):
        count=sum(13+(j<16472) for j in range(i,i+3))
        add(rows,job(i),'control',['shear',i],count,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),source_X2=CFG['source'],original=sha(x2.REG),lib=sha(x2.LIB))
def verify(d):check(all(d[k]==v for k,v in binding().items()),'X3 seal')
def prior(k):
    path,d=verified_job(k)
    check(path==XW/k and d['source']==CFG['source']and sha(path/'data.json')==d['digest'],'signed X2 input')
    return read(path/'data.json')
def await_inputs(report):
    gate=prior(x2.GATE)
    check(gate['matched']and gate['active']=='mid' and gate['fixed']=='search','X2 selection')
    check(read(XW/x2.LABEL/'boundary.json')['lib']==report['lib'],'same binary')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    other=BASE/('MCP-RL-p04-'+CFG['p4'][:12])/'work/p04/P14P4/latest.json'
    return len(active)+len(read(other).get('active',[]))<int(os.getenv('P14_CPU_WORKERS','15'))
def physical(out,i):
    env=sim.environment(x2.LIB);records=[];checks=[];count=0
    for j in range(i,i+3):
        meta=prior(x2.job('entry',j));check(meta['entered'],'X2 native entry')
        f=XW/x2.job('entry',j)/'integration.npz'
        check(sha(f)==meta['state'],'entry state')
        with np.load(f)as q:state=q['q0'],q['state']
        a=next(r for r in prior(x2.job('control-check',j))['arms'] if r['scene']=='grip16'and r['variant']=='mid')
        b,*_=x2.scene(env,state,j,'grip16','mid','check')
        check(a['ctrl_hash']==b['ctrl_hash'] and a['stop']==b['stop'] and a['slip_m']==b['slip_m'],'replica')
        checks.append([j,b['ctrl_hash']]);count+=1
        for field in y.SPEC['worlds']+(['hard']if j<16472 else []):
            stage='long'if field=='hard'else 'check'
            put(out/'live.json',dict(phase=f'{j}_{field}',completed=count,at=now(),planned=sum(13+(p<16472)for p in range(i,i+3))))
            v,z,e,r,L=x2.scene(env,state,j,field,'shear',stage)
            name=str(j)+'_'+v['key']
            path=out/(name+'.npz')
            np.savez_compressed(path,command=z[:,37:49],state=z[::5,:37],stride=5,ref=r[::5],events=z[:,73:88].astype('f4'),
                checks=z[:,112:128].astype('f4'),patch=e[:,36:61].astype('f4'),estimate=e[:,:12].astype('f4'),
                response=e[:,192:208].astype('f4'),innovation=e[:,224:240].astype('f4'),lifts=L)
            v.update(trajectory_sha256=sha(path),key=name)
            records.append(v);count+=1
    return dict(physical=count,checks=checks,arms=records)
def run(out,row,rev):
    if row['kind']=='summary':
        from .report_round import pair
        rec=[s.get(k)for k in row['needs']];additional=[a for t in rec for a in t['arms']]
        check(len(additional)==296 and sum(len(t['checks'])for t in rec)==24,'X3 counts')
        allrows=additional+[a for i in x2.TEST for stage in (['check','long']if i<16472 else ['check'])
                           for a in prior(x2.job('control-'+stage,i))['arms']]
        def selected(stage,stress):return [v for v in allrows if v['stage']==stage and v['pressure']==stress]
        data=dict(original=CFG['source'],replicated=24,new_arms=len(additional),formal=False)
        for phase,st,key in [('check',False,'check'),('check',True,'pressure'),('long',False,'long')]:
            z=selected(phase,st)
            data[key]=dict(shear_against_mid=pair(z,'shear','mid'),shear_against_base=pair(z,'shear','base'),
                           summary=s.table([v for v in z if v['variant']=='shear']))
        count=0
    else:
        data=physical(out,row['args'][1]);count=data['physical'];check(count==row['positions'],'coverage')
    put(out/'data.json',data)
    return dict(status='measured',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
