"""Independent development entries. Joint counterfactual coverage and matched transfer."""
from .common import *
from . import j2,v4,v5,b2,p,s,s3,o_sim as sim
from .report_round import difference,pair
from pathlib import Path
import numpy as np
LABEL='P14J3'
D=W/LABEL
PREFIX='P04-dev-PX14J3-'
PLAN=ROOT/'experiments/terrain_memory/p14/j3-protocol.json'
REG=PLAN.with_name('j3.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
END=PREFIX+'summary'
IDS=range(16248,16272)
def entry(i):return PREFIX+'entry-'+str(i)
def job(i):return PREFIX+'control-tree-'+str(i)
def extra(i):return PREFIX+'control-fixed-'+str(i)
def build():
    rows={}
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,ram=2.5,disk=1)
    for i in IDS:add(rows,job(i),'control',['tree',i],73,[entry(i)],ram=2,disk=1)
    for i in IDS:add(rows,extra(i),'control',['fixed',i],37,[job(i),entry(i)],ram=1.8,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(v5.LIB),veto=j2.binding()['veto'],original=sha(j2.REG),previous=CFG['J2'])
def verify(a):check(all(a[k]==v for k,v in binding().items()),'J3 stamp')
def await_inputs(info):
    old=BASE/('MCP-RL-p04-'+CFG['J2'][:12])/'work/p04'
    check(read(old/j2.LABEL/'boundary.json')['veto']==info['veto']and not j2.signed(old,CFG['J2'],j2.END)['permitted'],'J2 seal')
    b=BASE/('MCP-RL-p04-'+CFG['B2'][:12])/'work/p04'
    check(j2.signed(b,CFG['B2'],b2.END)['fits']==0,'B2 decision')
    v=BASE/('MCP-RL-p04-'+CFG['V5'][:12])/'work/p04'
    check(read(v/v5.LABEL/'boundary.json')['lib']==info['lib'],'same moving kernel')
    check(not set(IDS)&set(j2.IDS),'distinct inputs')
def priority(r):return (dict(fixed=0,tree=1,entry=2,summary=3)[r['args'][0]],r['args'])
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    peers=0
    for name in ('V5','V4','Z4'):
        f=BASE/('MCP-RL-p04-'+CFG[name][:12])/'work/p04'/('P14'+name)/'latest.json'
        peers+=len(read(f).get('active',[]))
    return len(active)+peers<int(os.getenv('P14_CPU_WORKERS','15'))
def design(i):return j2.design(i,IDS.start,len(IDS))
def state(i):
    q=s.get(entry(i))
    if not q['entered']:return None
    f=W/entry(i)/'integration.npz';check(sha(f)==q['state'],'entry state')
    with np.load(f)as t:return t['q0'],t['state']
def configure(arm,speed,phase,env):
    opt=j2.params() if arm in ('guard','both')else s3.params('S2',None,'normal')
    opt['obs'][13]=5 if arm in ('Y5','both')else 0
    if phase=='fifo':opt['hold']=1
    return dict(env=env,speed=speed,n=3000,horizon=130,**opt)
def measure(out,i,initial,tree=None,subset=None):
    env=sim.environment(v5.LIB)
    first=s.get(job(i))if tree is None else tree
    d=first['spec'];saved=first['rows'][::18];count=0;rows=[]
    def config(arm,phase,speed):return dict(start=initial,parent=i,route=d['route'],**configure(arm,speed,phase,env))
    slow=config('both','slow',.5)
    v,tr,e,r=j2.control(slow)
    t=v['event'];f=v['watch'];index=t if t>=0 and f in (0,1)else min(len(tr)-1,1775)
    x0=float(tr[index,0]+(e[index,100+3*f]if f in (0,1)else .28)-.070)
    count+=1
    for phase,speed,origin,menu in [('normal',.9,first['x0'],v4.MODES),('fifo',.9,first['x0'],['base','both']),('slow',.5,x0,v4.MODES)]:
        for h,material in enumerate(d['params']):
            if subset is not None and h not in subset:continue
            for arm in menu:
                name=f'{phase}_h{h}_{arm}'
                if arm=='both' and phase=='normal':
                    a=dict(saved[h],borrowed=True,origin=job(i))
                    check(a['pre']==a['post']==a['swing']==0 and a['field']==h,'fixed tree controls')
                else:
                    put(out/'live.json',dict(phase=name,at=now(),completed=count,planned=37))
                    a,z,raw,r=j2.control(config(arm,phase,speed),terrain=p.FAMILIES[h],length=d['width'],map_params=material,
                                      offset=origin-(.68+1.9*speed))
                    g=s.audit(a,z,raw);count+=1
                    if phase=='slow'and h==0 and arm=='both':check(v['ctrl_hash']==a['ctrl_hash'],'slow sham reference')
                    check(raw[-1,186]==0,'surface orientation')
                    file=out/(name+'.npz')
                    np.savez_compressed(file,state=z[::5,:37],stride=5,command=z[:,37:49],ref=r[::5],checks=z[:,112:128].astype('f4'),
                            events=z[:,73:88].astype('f4'),clock=raw[:,24:35].astype('f4'),loads=raw[:,12:16].astype('f4'),
                            estimate=raw[:,:12].astype('f4'),patch=raw[:,36:61].astype('f4'),history=raw[:,240:256].astype('f4'),
                            boundary=raw[:,180:191].astype('f4'),lifts=g)
                    a.update(field=h,borrowed=False,key=name,trajectory_sha256=sha(file),
                         rate_error=float(max(raw[-1,184],raw[-1,188])),extra_sweeps=int(raw[-1,190]))
                a.update(variant=arm,scene=p.FAMILIES[h],stage=phase)
                rows.append(a)
    return dict(arms=rows,physical=count,parent=i,x_slow=x0)
def summarize(trees,matched):
    valid=[d for d in trees if d.get('entered')]
    out=dict(entrances=len(valid),omitted=[d['parent']for d in trees if not d.get('entered')],formal=False,train=False)
    if not valid:return out
    check(len(valid)==sum(len(d['arms'])==40 for d in matched),'paired fixed groups')
    stats=j2.report(trees)
    # Only use the finite-table envelopes and actual counts. J2 enrollment thresholds refer to 48, not 24.
    for k in ('permitted','permission_basis','filters'):stats.pop(k)
    out['tree']=stats
    allrows=[v for a in matched for v in a['arms']]
    residual=[v['rate_error']for g in valid for v in g['rows']]+[v['rate_error']for v in allrows if not v['borrowed']]
    out['max_error']=max(residual);out['invalid']=sum(r>1.e-5 for r in residual)
    for key in ('normal','fifo','slow'):
        table={};cmp={}
        arms=[t for t in allrows if t['stage']==key]
        for name in sorted(set(a['variant']for a in arms)):
            g=[r for r in arms if r['variant']==name]
            table[name]=dict(n=len(g),strict=sum(a['qualified']for a in g),motion=sum(a['success']for a in g),
                exposed=sum(a['patch_tick']>=0 for a in g),strict_touched=sum(a['patch_tick']>=0 and a['qualified']for a in g),
                per_field=[sum(a['qualified']and a['field']==h for a in g)for h in range(4)],
                bad_lifts=sum(a['unverified_lifts']for a in g),lifts=sum(a['lift_requests']for a in g),
                joint=sum(a['stop']=='joint_range'for a in g))
        for m,n in [('both','base'),('both','Y5'),('both','guard'),('Y5','base'),('guard','base')]:
            if n in table and m in table:cmp[m+'-'+n]=pair(arms,m,n)
        out[key]=dict(summary=table,comparisons=cmp)
    return out
def run(out,row,rev):
    stage,*p0=row['args'];n=0
    if stage=='entry':
        from .m_run import fresh
        initial=fresh(out,p0[0]);n=1
        d=dict(parent=p0[0],entered=initial is not None,state=sha(out/'integration.npz')if initial else None)
    elif stage=='summary':
        d=summarize([s.get(job(i)) for i in IDS],[s.get(extra(i))for i in IDS])
    else:
        i=p0[0];initial=state(i)
        if initial is None:d=dict(parent=i,entered=False,arms=[],physical=0)
        else:d=j2.physical(out,i,initial,lib=v5.LIB,custom=design(i))if stage=='tree'else measure(out,i,initial)
        n=d['physical'];check(n in (0,row['positions']),'J3 positions')
    put(out/'data.json',d)
    return dict(status='measured'if d.get('entered',True)else 'no_entry',physical=n,positions=row['positions'],digest=sha(out/'data.json'))
