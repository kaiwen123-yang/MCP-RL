"""Surface velocity sensitivity. Keep each frozen controller and scoring gate unchanged."""
from .common import *
from . import c2,j2,p,s,o_sim as sim
from .report_round import pair,difference
from pathlib import Path
import numpy as np
LABEL='P14V2'
D=W/LABEL
PREFIX='P04-dev-PX14V2-'
PLAN=ROOT/'experiments/terrain_memory/p14/v2-protocol.json'
REG=PLAN.with_name('v2.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/ratesV2/v2_trot.so'
END=PREFIX+'summary'
MODES=['fixed_boundary','lag','coupled','preview']
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in j2.IDS:add(rows,job(i),'control',['recession',i],15,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(LIB),J2=CFG['J2'],boundary=sha(ROOT/'scripts/p14/v2_boundary.hpp'),
                control=sha(ROOT/'scripts/p14/s3_pair.hpp'))
def verify(d):check(all(d[k]==x for k,x in binding().items()),'V2 identity')
def await_inputs(report):
    check(c2.CFG['J2']==CFG['J2']and j2.CFG['A2']==CFG['A2'],'J2 source')
    check(j2.signed(c2.JW,CFG['J2'],j2.END)['entered']==48,'all entries')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    peer=BASE/('MCP-RL-p04-'+CFG['C2'][:12])/'work/p04/P14C2/latest.json'
    return len(active)+len(read(peer).get('active',[]))<int(os.getenv('P14_CPU_WORKERS','15'))
def conditions(i):
    for h in range(4):
        yield h,0,False
        if h<2:yield h,2,False
        else:
            if h==2+i%2:yield h,3,False
            for k in (1,2):
                yield h,k,False
                yield h,k,True
def setup(i):
    state,d,x0,prior=c2.source(i)
    _,args=j2.setup(i,state,LIB,d)
    m=args['env'][0]
    check(m.opt.timestep==.0002 and m.opt.cone==1 and m.opt.integrator==0 and m.nv==18 and m.na==0,'elliptic plant')
    commands=[]
    for v in prior:
        f=c2.JW/j2.job(i)/(v['key']+'.npz')
        check(sha(f)==v['trajectory_sha256'],'old trajectory')
        with np.load(f) as tr:cmd=tr['command']
        check(p.hash_rows(cmd)==v['ctrl_hash'],'command hash')
        commands.append(cmd)
    return d,x0,args,prior,commands
def statistics(force,average,steps):
    # The previous average interval is complete at the current pre-control sample.
    a=force[:steps];b=average[:steps]
    if not len(a):return dict(zero=0,discord=0,flips=0,n=0)
    return dict(zero=int((a<1).sum()),discord=int(((a<1)&(b>15.)).sum()),flips=int(np.count_nonzero((a[1:]<1)!=(a[:-1]<1))),n=len(a))
def trial(out,i,examples=None):
    d,x0,setup0,prior,commands=setup(i)
    rows=[];original={}
    import mujoco as mj
    check(mj.get_mjcb_control() is None,'unexpected registered control callback')
    for h,k,fixed in (examples if examples is not None else conditions(i)):
        old=prior[h];ref=commands[h];t=old['event'];watch=old['watch']
        check(t>0 and watch in (0,1),'original trigger')
        name=f'h{h}_m{k}_'+('forced'if fixed else 'loop')
        put(out/'live.json',dict(at=now(),phase=name,planned=15,completed=len(rows)))
        args=setup0.copy()
        if fixed:
            n=min(len(ref),t+60);args['n']=n;config=np.r_[0,k,1,ref[:n].ravel()]
        else:config=[0,k,0]
        a,z,e,r=sim.run(**args,policy=config,**j2.terrain(d,h,x0))
        check(mj.get_mjcb_control() is None,'callback retained past episode')
        check(e[:,186].max()==0,'incompatible constraint')
        neutral=(k in (0,3)or h<2)
        if neutral:
            check(all(a[key]==old[key]for key in ('ctrl_hash','ticks','stop','slip_m','rmse','event','decision','consumed')),'V2 identity')
        if fixed:check(np.array_equal(z[:,37:49],ref[:len(z)]),'open-loop controls')
        tr=s.audit(a,z,e)
        actual=e[:,12+watch];high=e[:,128:168].reshape(-1,10,4)[:,:,watch]
        begin=max(1,t);end=min(len(e),t+60)
        window=actual[begin:end]
        prev=high[begin-1:end-1].mean(1)
        if k==0:original[h]=(window.copy(),prev.copy(),z[:,:49].copy())
        f0,b0,ref0=original[h]
        prefix=old['patch_tick']
        if prefix>=0:
            check(np.array_equal(z[:prefix,:49],ref0[:prefix]),'changed before material')
        length=min(len(f0),len(window))
        before=statistics(f0,b0,length);current=statistics(window,prev,length)
        kval=max(float(e[-1,184]),float(e[-1,188]))
        strict,u=p.loss(a)
        a.update(field=h,variant=MODES[k],key=name,scene=p.FAMILIES[h],mode=k,forced=fixed,
            identity=neutral,plan_valid=not fixed,qualified=bool(strict and not fixed),utility=u if not fixed else None,
            original_event=t,target=watch,window_n=length,zero=current['zero'],discord=current['discord'],
            flips=current['flips'],delta_zero=current['zero']-before['zero'],delta_discord=current['discord']-before['discord'],
            delta_flips=current['flips']-before['flips'],full_window=length==60,coupling_mismatch=kval,
            reference_adjustment=float(e[-1,187]),internal_solves=int(e[-1,185]),moving_contacts=int(e[-1,189]),
            model_valid=bool(kval<=1.e-5),reached_bottom=bool(d['params'][h][2]>0 and a['max_yield_m']>=d['params'][h][2]-1.e-7),
            pose_prefix=prefix,contact_in_window=bool((e[begin:end,52+watch]>0).any()),active_command_rows=len(z),
            command_complete=bool(not fixed or len(z)==args['n']),exposed=bool(a['patch_tick']>=0))
        file=out/(name+'.npz')
        payload=dict(actual=e[:,12:16].astype('f4'),substeps=e[:,128:168].astype('f4'),plant=e[:,180:190].astype('f4'),
                 patch=e[:,36:61].astype('f4'),lifts=tr)
        if not neutral:payload.update(state=z[::5,:37],ref=r[::5],stride=5,command=z[:,37:49],
             checks=z[:,112:128].astype('f4'),events=z[:,73:88].astype('f4'),clock=e[:,24:35].astype('f4'),
             estimate=e[:,:12].astype('f4'),history=e[:,240:256].astype('f4'))
        np.savez_compressed(file,**payload)
        a.update(trajectory_sha256=sha(file),original_hash=old['trajectory_sha256'])
        rows.append(a)
    return dict(parent=i,arms=rows,physical=len(rows))
def assess(rows):
    name=lambda v:'forced'if v['forced']else 'closed'
    base=[v for v in rows if v['mode']==0]
    result={}
    for k in ('lag','coupled'):
        for fixed in (False,True):
            selected=[a for a in rows if a['variant']==k and a['forced']==fixed]
            ids=sorted({r['parent']for r in selected})
            effect=lambda key:difference([np.mean([r[key] for r in selected if r['parent']==i])for i in ids])
            check(2*len(ids)==len(selected)==len(base),'paired conditions')
            item=dict(n=len(selected),invalid=sum(not v['model_valid']for v in selected),contact=sum(v['contact_in_window']for v in selected),
                    delivered=sum(v['command_complete']for v in selected),window60=sum(v['full_window']for v in selected),
                    measurements=sum(v['window_n']for v in selected),below1=sum(v['zero']for v in selected),
                    inconsistent=sum(v['discord']for v in selected),residual_max=max(v['coupling_mismatch'] for v in selected),
                    scope=name(selected[0]),gain_low_force=effect('delta_zero'),gain_mismatch=effect('delta_discord'),
                    gain_flips=effect('delta_flips'))
            if not fixed:
                item.update(paired=pair(base+selected,k,MODES[0]),joint=sum(r['stop']=='joint_range'for r in selected),
                    bottom=sum(r['reached_bottom']for r in selected),bad_lifts=sum(r['unverified_lifts']for r in selected),
                    total_lifts=sum(r['lift_requests']for r in selected))
            result[k+'_'+name(selected[0])]=item
    return dict(comparisons=result,original=dict(n=len(base),below1=sum(v['zero']for v in base),wrong=sum(v['discord']for v in base),
        lifts=sum(v['lift_requests']for v in base),bad_lifts=sum(v['unverified_lifts']for v in base),
        joint=sum(v['stop']=='joint_range'for v in base),bottom=sum(v['reached_bottom']for v in base)))
def summarize(rows):
    total=sum(a['identity']for a in rows)
    check(len(rows)==720 and total==336,'V2 count')
    a=[v for v in rows if v['field']>=2 and v['mode']!=3]
    return dict(identities=total,full=assess(a),additional47=assess([v for v in a if v['parent']!=16200]),
           first_example=assess([v for v in a if v['parent']==16200]),model_check=all(v['model_valid']for v in rows),formal=False)
def run(out,row,rev):
    if row['kind']=='summary':
        info=summarize([a for k in row['needs'] for a in s.get(k)['arms']]);count=0
    else:
        info=trial(out,row['args'][1]);count=info['physical']
        check(count==row['positions'],'trajectory count')
    put(out/'data.json',info)
    return dict(status='measured',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
