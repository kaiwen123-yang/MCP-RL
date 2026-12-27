"""Public-record replay using the compiled controller path for the original and alternative updates."""
from .common import ROOT, sha, read, check, now, put
from . import k5_replay as k, k5, k6, observer_bound as bound
from p09.reward import scoped
import numpy as np
import ctypes as ct
import hashlib


PLAN=ROOT/'experiments/terrain_memory/p14/k7-protocol.json'
CFG=read(PLAN)
LIB=ROOT/'work/measuredK7/k7_readout.so'
primary='force_pair'
baseline=dict(right='right',force='force_only',balance='balance')
estimate=scoped(k.estimate,LIB=LIB)


def variants(full):
    for base in ['right','force','balance']:
        group=list(CFG['treatments']) if full and base!='balance'else (
                    ['unchanged','dwell','pair'] if full else ['dwell','pair'] if base!='balance' else [])
        for method in group:yield base+'_'+method,CFG['core'][base],CFG['treatments'][method]


def change(x,scenario):
    u=x.copy()
    if scenario=='effort_085':u[:,24:36]*=.85
    elif scenario=='effort_115':u[:,24:36]*=1.15
    elif scenario=='effort_delayed':u[1:,24:36]=x[:-1,24:36]
    else:check(scenario=='as_recorded','effort case')
    return u


def solve(feet,w,rule):
    # Independent vectorized implementation with explicit enumeration of all six pairs.
    n=len(feet);answer=np.zeros((n,6));answer[:,4:6]=-1.
    if rule in (1,2,5):
        total=w.sum(1)
        answer[:,:3]=(feet*w[:,:,None]).sum(1)/np.maximum(total,1.e-18)[:,None]
        answer[:,3]=np.minimum(1.,total/.9)
    elif rule:
        for i in range(4):
            for j in range(i+1,4):
                gap=feet[:,i]-feet[:,j]
                cost=1.+((gap[:,:2]**2).sum(1)/.12**2)**2+(gap[:,2]/.10)**4
                score=np.minimum(1.,np.minimum(w[:,i],w[:,j])/.45)/cost
                a=score>answer[:,3]
                answer[a,:3]=(feet[a,i]+feet[a,j])*.5
                answer[a,3]=score[a]
                answer[a,4:6]=[i,j]
    return answer


def apply(x,base,rule):
    n=len(x);log=np.zeros((n,24))
    setrule=ct.CDLL(str(LIB)).k7_set
    setrule.argtypes=[ct.c_int,ct.c_void_p];setrule.restype=None
    setrule(rule,log.ctypes.data)
    try:y=estimate(x,base)
    finally:setrule(0,None)
    check(np.all(log[1:,22]==rule)and np.isfinite(log).all(),'compiled settings')
    check(np.max(abs(y[1:,:3]-log[1:,:3]-log[1:,9:12]))<1.e-10,'velocity output')
    check(np.max(abs(y[1:,:3]-y[:-1,:3]-.002*y[1:,8:11]-log[1:,9:12]))<1.e-9,'IMU and anchor')
    check(np.max(abs(log[1:,9:12]))<=.045*.14+1.e-10,'bounded correction')
    # Recompute every load and every gain, checking alternate kinematics on a strided subset.
    z,w,_,_=raw_load(y)
    check(np.max(abs(w-log[:,16:20]))<1.e-12,'dwell and load')
    j=np.arange(1,n,47);trace=log[j]
    if rule in (4,5):z=y[:,23:35].reshape(-1,4,3)
    v=solve(z[j],w[j],rule)
    check(np.allclose(trace[:,6:9],v[:,:3],rtol=1.e-9,atol=1.e-10) and
          np.allclose(trace[:,13],v[:,3],rtol=1.e-10,atol=1.e-10),'independent reference')
    direct=rule in (1,5,6)
    floor=v[:,3]if direct else np.maximum(0.,v[:,3]-trace[:,12])
    expected=(trace[:,:3]if direct else trace[:,3:6])+.045*floor[:,None]*np.clip(v[:,:3]-trace[:,:3],-.14,.14)
    check(np.max(abs(expected-y[j,:3]))<1.e-9 and np.allclose(floor,trace[:,14]),'update')
    return y,log


def raw_load(y):
    n=len(y);bw=149.17486248000003
    raw=np.clip(y[:,35:47].reshape(n,4,3)[:,:,2],0.,3.*bw)
    raw[0]=[.5*bw,0.,0.,.5*bw]
    contact=raw>.10*bw
    valid=np.zeros_like(contact)
    valid[2:]=contact[:-2]&contact[1:-1]&contact[2:]
    return y[:,11:23].reshape(n,4,3),valid*np.minimum(1.,raw/(.4*bw)),contact,raw


def sensors(y,z):
    u=z[1:]
    vz=abs(y[:,2])
    i=np.flatnonzero(vz>1.)
    return dict(n=len(y),vz_peak=float(vz.max()),end=y[-1,:3].tolist(),
                first_large_z=float(i[0]*.002)if len(i)else None,large_z_fraction=float(np.mean(vz>1.)),
                effective=float(np.mean(u[:,15]>.05)),original=float(np.mean(u[:,12]>.05)),
                fallback=float(np.mean(u[:,14]>.05)),mean_beta=float(u[:,13].mean()),
                correction_max=float(np.abs(u[:,9:12]).max()),mean_increment=float(np.linalg.norm(u[:,9:12],axis=1).mean()))


def evaluate(bag,i,prior,out):
    result=[];obs=[];traces={};reference=bag[0]
    source={(r['phase_ns'],r['case'],r['ticks'],r['method']):r for r in prior['metrics']}
    for phase in k5.CFG['phase_ns']:
        clock,x,*_=k.sample(bag[1:],phase)
        digest=hashlib.sha256(x.tobytes()).hexdigest()
        check(next(r['sensor_digest']for r in prior['timing']if r['phase_ns']==phase)==digest,'same received bytes')
        for scenario in (k5.CFG['scenario'] if not phase else ['as_recorded']):
            full=not phase and scenario=='as_recorded'
            u=change(x,scenario);vel={}
            for name,b,m in variants(full):
                put(out/'live.json',dict(at=now(),record=i,phase=phase,case=scenario,method=name))
                y,z=apply(u,b,m)
                vel[name]=y[:,:3].copy()
                obs.append(dict(phase_ns=phase,case=scenario,method=name,**sensors(y,z)))
                del y,z
            for n in k5.CFG['windows_ticks']:
                rows,data=k6.outcomes(clock,x,vel,reference,n,scenario,phase)
                for r in rows:
                    check(r['valid']==source[phase,scenario,n,'right']['valid'],'same target coverage')
                    if r['method'].endswith('_unchanged'):
                        old=source[phase,scenario,n,baseline[r['method'].split('_')[0]]]
                        for key in ['rmse','vertical_rmse','heading_vector_rmse','mae','p95']:
                            check((not r['valid']and r[key]==old[key]==None)or
                                  (r['valid']and abs(r[key]-old[key])<1.e-9),'original readout')
                    result.append(r)
                for name,r in data.items():
                    if name!='observed'and not name.endswith('_unchanged'):traces['w'+str(n)+'_'+name]=r
            del vel
    check(len(obs)==41 and len(result)==82,'full grid')
    f=out/'additional.npz';np.savez_compressed(f,**traces)
    return dict(metrics=result,sensors=obs,added=sha(f))
