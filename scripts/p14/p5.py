"""Fixed mechanical transfer to unseen P4 roots. No selector, no privileged sensor in S2."""
from .common import *
from . import p4,p,s,x,z,y,o_sim as sim
from .report_round import pair,difference
import numpy as np
LABEL='P14P5'
D=W/LABEL
PREFIX='P04-dev-PX14P5-'
PLAN=ROOT/'experiments/terrain_memory/p14/p5-protocol.json'
REG=PLAN.with_name('p5.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/eventP5/p5_trot.so'
END=PREFIX+'summary'
ZW=BASE/('MCP-RL-p04-'+CFG['z'][:12])/'work/p04'
BOUND=ROOT/'results/terrain_memory/p14/round-20261226/p4/summary.json'
FRESH=range(16488,16500)
ALL=[*z.PARENTS,*FRESH]
ARMS={'base':(0,0),'fixed':(2,2),'full':(1,9),'natural':(0,9),'retain':(1,4),'combined':(1,8),
      'always':(0,0),'shear':(0,0)}
def entry(i):return PREFIX+'entry-'+str(i)
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in FRESH:add(rows,entry(i),'entry',['entry',i],1,ram=2.4,disk=1)
    for i in ALL:
        new=i in FRESH
        add(rows,job(i),'control',['fixed',i],65 if new else 57,[entry(i)] if new else [],ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),P4=sha(p4.LIB),S2=sha(LIB),continuous=sha(x.LIB),bound=sha(BOUND),
               Z=CFG['z'],observer=sha(sim.FITROOT/'history_2601.npz'))
def verify(d):check(all(d[k]==v for k,v in binding().items()),'P5 stamp')
def await_inputs(report):
    check(report['bound']==CFG['summary_sha256'],'P4 evidence')
    a=read(BOUND)
    check(not a['permission']and a['origin']==CFG['p4'] and a['matched']==a['identity']==40
          and all(t['best_fixed_pair']==[1,9]for t in a['expanded'].values()),'P4 fixed action')
    for name,key,lib,r in [('p4','P4','lib','P14P4'),('x','continuous','lib','P14X')]:
        st=BASE/('MCP-RL-p04-'+CFG[name][:12])/'work/p04'/r/'boundary.json'
        check(read(st)[lib]==report[key],'unchanged '+name)
    check(read(ZW/z.LABEL/'complete.json')['phase']=='complete','source')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):return len(active)<int(os.getenv('P14_CPU_WORKERS','15'))
def original(k):
    path,d=verified_job(k)
    check(path==ZW/k and d['source']==CFG['z'] and sha(path/'data.json')==d['digest'],'Z')
    return read(path/'data.json')
def inputs(i):
    if i in z.PARENTS:
        f=ZW/z.entry(i);info=original(z.entry(i))
    else:
        check(i in FRESH,'dev id')
        f=W/entry(i);info=s.get(entry(i))
    if not info['entered']:return None
    check(sha(f/'integration.npz')==info['state'],'physical inputs')
    with np.load(f/'integration.npz')as q:return q['q0'],q['state']
def design(i):
    check(i in FRESH,'P5 assignments')
    j=i-FRESH.start;u=((j*7+1)%12+.5)/12;w=((j*5+4)%12+.5)/12
    mu=.105+.105*u;strength=53+32*w;depth=.0185-.013*w;k=.0044-.0029*w
    return dict(route=(j//2)%2,length=.135 if (j%3==0 or j%3==1 and j%2==0)else .315,
        params=[(.5,1.e4,0.,0.),(mu,1.e4,0.,0.),(.5,strength,depth,k),(mu,strength,depth,k)])
def settings(env,permission,name):
    a,b=ARMS[name]
    if name in ('shear','always'):
        opts=x.params('Y_'+permission)
        if name=='shear':opts['obs'][13]=4
        return dict(opts,env=env['continuous'])
    flags,post=p4.ACTIONS.get(b,(0,b))
    opts=x.params('M_S2')if permission=='S2'else dict(sense=0,obs=env['observer'])
    return dict(opts,env=env[permission],pre=a,post=post,policy=[p4.CFG['duration_ticks'],flags,*y.SPEC['args']])
def systems():
    return dict(truth=sim.environment(p4.LIB),S2=sim.environment(LIB),continuous=sim.environment(x.LIB),
                observer=sim.observer('history_2601'))
def assess(a,h,name,mode):
    qualified,utility=p.loss(a)
    a.update(variant=name,scene=p.FAMILIES[h],field=h,permission=mode,qualified=qualified,utility=utility,
             measured_lag_ms=2*(a['event']-a['patch_tick'])if min(a['patch_tick'],a['event'])>=0 else None)
    return a
def physical(out,i,short=False):
    state=inputs(i)
    if state is None:return dict(parent=i,physical=0,arms=[],reason='entry')
    history=i in z.PARENTS
    env=systems();reused=0;records=[];index={}
    old=original(z.job(i))if history else None
    spec=old['spec']if history else design(i)
    args=dict(start=state,parent=i,speed=.9,route=spec['route'],n=3000)
    if history:x0=old['x0']
    else:
        loc,z0,e0,r0=sim.run(**args,**settings(env,'truth','base'))
        if loc['event']<9 or loc['watch']<0:return dict(parent=i,physical=1,arms=[],reason='locator')
        x0=float(z0[loc['event'],100+3*loc['watch']]-.055)
    def trial(h,mode,name):
        return sim.run(**args,terrain=p.FAMILIES[h],length=spec['length'],map_params=spec['params'][h],
              offset=x0-(.68+1.9*.9),**settings(env,mode,name))
    if history:
        index={(a['field'],'base'if a['name']=='M'else 'fixed'):a for a in old['arms'] if a['name']in ('M','fixed')}
        h=i%4;name='base'if i%8<4 else 'fixed';r=index[h,name]
        v,*_=trial(h,'truth',name)
        check((v['ctrl_hash'],v['stop'],v['ticks'],v['event'])==(r['ctrl_hash'],r['stop'],r['ticks'],r['event']),'Z replica')
        identity=dict(field=h,variant=name,hash=v['ctrl_hash'])
    else:identity=None
    count=1
    for h in range(4):
        for mode in ('truth','S2'):
            commands={};by={}
            for name in ARMS:
                key=f'c{h}_{mode}_{name}'
                if history and mode=='truth'and name in ('base','fixed'):
                    a=index[h,name].copy();file=ZW/z.job(i)/(a['key']+'.npz')
                    check(sha(file)==a['trajectory_sha256'],'Z command stream')
                    with np.load(file)as z0:cmd=z0['command']
                    a.update(source_job=z.job(i),borrowed=True);reused+=1
                else:
                    put(out/'live.json',dict(at=now(),phase=key,completed=count,planned=57 if history else 65))
                    a,trace,e,ref=trial(h,mode,name);cmd=trace[:,37:49].copy()
                    if mode=='S2':s.audit(a,trace,e)
                    file=out/(key+'.npz')
                    np.savez_compressed(file,command=cmd,state=trace[::5,:37],ref=ref[::5],stride=5,
                       events=trace[:,73:88].astype('f4'),checks=trace[:,112:128].astype('f4'),
                       patch=e[:,36:61].astype('f4'),clock=e[:,24:35].astype('f4'),estimate=e[:,:12].astype('f4'),
                       loads=e[:,12:16].astype('f4'),response=e[:,192:208].astype('f4'))
                    a.update(key=key,trajectory_sha256=sha(file),borrowed=False);count+=1
                check(len(cmd)==a['ticks'],'command duration')
                commands[name]=cmd;by[name]=assess(a,h,name,mode)
                records.append(a)
            if short and mode=='S2':return dict(arms=records,identity=identity)
            for alt in ['base','natural','combined','retain','fixed','always','shear']:
                n=min(len(commands['full']),len(commands[alt]))
                ids=np.flatnonzero((commands['full'][:n]!=commands[alt][:n]).any(1))
                time=int(ids[0])if len(ids)else -1
                row=by['full'];row['first_vs_'+alt]=time
                if alt in ('retain','combined','natural','base','fixed'):
                    slot=row['consumed']if alt in ('retain','combined') else row['event']
                    check(time<0 or 0<=slot<=time,'change before permitted time')
    return dict(parent=i,physical=count,arms=records,spec=spec,x0=x0,reused=reused,identity=identity)
def report(groups):
    result=dict(formal=False,missing=[d['parent'] for d in groups if not d['arms']],
             reused=sum(d.get('reused',0)for d in groups),new_control=sum(d['physical']for d in groups),
             replicas=sum(bool(d.get('identity'))for d in groups))
    for title,part in [('Z',z.PARENTS),('fresh',FRESH)]:
        result[title]={}
        for mode in ('truth','S2'):
            allrows=[v for r in groups if r['parent']in part for v in r['arms']if v['permission']==mode]
            if not allrows:continue
            names=list(ARMS)
            table={};comp={}
            for n in names:
                r=[a for a in allrows if a['variant']==n]
                valid=[a['measured_lag_ms']for a in r if a['measured_lag_ms']is not None]
                table[n]=dict(denom=len(r),qualified=sum(a['qualified']for a in r),motion=sum(a['success']for a in r),
                      utility=float(np.mean([a['utility']for a in r])),expired=sum(a['consumed']<0 for a in r),
                      missed=sum(a['patch_tick']<0 for a in r),aligned=sum(abs(v)<=2 for v in valid),
                      lag_ms=np.quantile(valid,[.1,.5,.9]).tolist() if valid else [])
                if n=='full':continue
                cmp=pair(allrows,'full',n)
                delta=[np.mean([a['utility']*(1 if a['variant']=='full'else -1)for a in allrows
                         if a['parent']==j and a['variant']in ('full',n)])*2 for j in sorted(set(a['parent']for a in r))]
                cmp.update(utility=difference(delta),different_commands=sum(a['first_vs_'+n]>=0 for a in allrows if a['variant']=='full'))
                comp[n]=cmp
            result[title][mode]=dict(table=table,comparisons=comp)
    return result
def run(out,row,rev):
    stage,*a=row['args']
    if stage=='entry':
        from .m_run import fresh
        state=fresh(out,a[0]);count=1
        obj=dict(parent=a[0],entered=state is not None,state=sha(out/'integration.npz')if state else None)
    elif stage=='summary':
        obj=report([s.get(k)for k in row['needs']if k.startswith(PREFIX+'control-')]);count=0
    else:
        obj=physical(out,a[0]);count=obj['physical']
        check(count in (0,1,row['positions']),'incomplete')
    put(out/'data.json',obj)
    return dict(status='no_entry'if obj.get('reason')else 'measured',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
