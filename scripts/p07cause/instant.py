"""Frozen pre-decision state analysis. No integration or simulated policies in closed loop.
Only the actuator response at this instant is exact given the recorded PD state.
The CPU forward-dynamics calculation is a diagnostic with a separate error audit.
"""
from pathlib import Path
import sys, os, numpy as np, csv
import mujoco as mj

B=Path('/root/autodl-tmp')
S=B/'P07-brake-cpu-1215'
sys.path.insert(0,str(B/'P07-policy-cpu-1215'))
from policy_compare import cases,forward,target,model as actor,SEEDS,PANELS,OUT
from p03.e11_work import model
m,geom,pin=model()
assert m.opt.timestep==.0002 and abs(m.body_subtreemass[1]-15.206408)<1e-6
mass=m.body_subtreemass[1]
sim=mj.MjData(m)
force=np.zeros(6)
nets=[actor(s)[0]for s in SEEDS]
with (S/'cases.csv').open()as f:
    meta={r['id']:r for r in csv.DictReader(f)}
def at_pose(q,v,u):
    sim.qpos[:]=q;sim.qvel[:]=v;sim.ctrl[:]=u
    sim.qacc_warmstart[:]=0
    mj.mj_forward(m,sim)
    assert sim.time==0
    expected=np.clip(60*(u-q[7:])-5*v[6:],*m.actuator_forcerange.T)
    assert np.max(abs(sim.actuator_force-expected))<.0002
    g=np.zeros(3)
    for j in range(sim.ncon):
        mj.mj_contactForce(m,sim,j,force)
        c=sim.contact[j]
        i1,i2=m.geom_bodyid[c.geom]
        if (i1==0)==(i2==0):continue
        g+=(1 if i1==0 else -1)*(force[:3]@c.frame.reshape(3,3))
    return g/mass,sim.actuator_force.copy(),sim.ncon

records=[]
for panel in PANELS:
    logs=[dict(np.load(OUT/f'in-{s}-{panel}.npz')) for s in SEEDS]
    state=[dict(np.load(S/f'{s}-{panel}.npz')) for s in SEEDS]
    for case in cases(logs,'stop',panel):
        code=case['id'];i=case['si'];w=case['wi']
        assert code in meta and state[i]['world'][w]==case['world']
        g=state[i];r=logs[i];d=meta[code]
        angles=g['heading'][w];xy=np.array([[np.cos(angles),np.sin(angles),0],[-np.sin(angles),np.cos(angles),0]])
        ticks=np.arange(10)+case['origin']
        x=r['obs'][ticks,w];inputs=r['q0'][w,7:];bias=r['bias'][ticks,w]
        u={s:target(forward(nets[s],x),inputs,bias)for s in [i]+case['passes']}
        assert np.max(abs(u[i]-r['ctrl'][ticks,w]))<1e-5
        assert not np.any(bias)
        xx=x.copy()
        xx[:,42:44]=r['obs'][ticks-1,w,42:44]
        lag=target(forward(nets[i],xx),inputs,bias)
        for jj in range(10):
            k=100+jj*10
            q=g['qpos'][w,k].astype(float);v=g['qvel'][w,k].astype(float)
            assert np.max(abs(x[jj,:12]-(q[7:]-inputs)))<2e-6
            assert np.max(abs(x[jj,12:24]-.1*v[6:]))<2e-6
            assert np.max(abs(u[i][jj]-g['ctrl'][w,k+1]))<1e-5
            orig=u[i][jj].astype(float)
            accel,tau,n=at_pose(q,v,orig)
            vcom=g['contrib'][w,k:k+2].sum(-1)
            obs=xy@((vcom[1]-vcom[0])/.002)
            axis=xy@accel
            rec=dict(id=code,mode=d['mode'],ms=20*jj,ncon=n,ax=axis[0],ay=axis[1],observed_ax=obs[0],observed_ay=obs[1])
            a_lag,t_lag,_=at_pose(q,v,lag[jj].astype(float))
            rec['lag_y']=xy[1]@(a_lag-accel)
            rec['lag_tau']=np.linalg.norm(t_lag-tau)
            actions=[u[p][jj] for p in case['passes']]
            for name,ids in [('all',np.arange(12)),('abd',np.arange(0,12,3)),('thigh',np.arange(1,12,3)),('calf',np.arange(2,12,3))]:
                updates=[]
                for cur in actions:
                    trial=orig.copy();trial[ids]=cur[ids]
                    a1,t1,n1=at_pose(q,v,trial)
                    assert n==n1
                    updates.append([*(xy@(a1-accel)),np.linalg.norm(t1-tau)])
                for key,value in zip(('x','y','tau'),np.median(updates,axis=0)):
                    rec[name+'_'+key]=value
            records.append(rec)
with (Path(__file__).resolve().parent/'instant.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
assert len(records)==2210
for key in ['ax','ay']:
    x=np.array([r[key]for r in records]);y=np.array([r['observed_'+key]for r in records])
    print('baseline / next 2ms',key,'r',np.corrcoef(x,y)[0,1],'median error',np.median(abs(x-y)), 'obsmag',np.median(abs(y)), 'samesign',np.mean(x*y>0))
for mode in sorted({r['mode']for r in records}):
    g=[r for r in records if r['mode']==mode]
    print(mode,len(g))
    for t in [0,60,100,140,180]:
        q=[r for r in g if r['ms']==t]
        print(t,[(n,round(np.median([abs(z[n+'_y'])for z in q]),3))for n in ['all','abd','thigh','calf']])
