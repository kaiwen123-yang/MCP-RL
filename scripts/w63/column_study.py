"""Development-only equal-information short-horizon compression and zero-load recovery."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import nnls
from tm02.s1_material import ReferenceColumns
from w63.materials import ROOT, specimens, parameters, identity

DT = .002
AREA_SCALE = 1e6 * .025 * .001
TAU = np.array([.02, .055, .15, .4, 1.1, 3.])
GAPS = [.5, 1., 2., 4., 8., 12.]

def jobs(root):
    return [dict(id=f'a-columns-{m}', slots=1, deps=[], scratch_gib=.06,
                 argv=[sys.executable, '-m', 'w63.column_study', str(m)])
            for m in specimens()['train'] + specimens()['development']] + [
        dict(id='a-spectrum-forecast', deps=[f'a-columns-{m}' for m in specimens()['train']+specimens()['development']],
             slots=1, gpu_mib=2300, scratch_gib=.15, argv=[sys.executable,'-m','w63.column_study','fit'])]

def dump(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def original(m):
    key=f'a-columns-{m}'
    out=ROOT/'work/w63/jobs'/key
    out.mkdir(parents=True,exist_ok=True)
    clock=np.arange(1501)*DT
    # Independent virgin displacement-controlled coupons. Seeds and trajectories do not
    # depend on outcomes. The first eight support records precede all fitted predictions.
    rng=np.random.default_rng(863000+m)
    freq=rng.uniform(.3,2.1,(32,2)); phase=rng.uniform(0,2*np.pi,(32,2))
    base=rng.uniform(.0065,.011,(32,1))
    amp=rng.uniform(.0004,.0011,(32,2))
    x=base+(amp[...,None]*np.sin(2*np.pi*freq[...,None]*clock+phase[...,None])).sum(1)
    x*=np.minimum(clock[None,:]/.16,1.)
    law=ReferenceColumns(parameters(m))
    e=np.zeros((len(x),2)); q=e.copy()
    stress=np.zeros_like(x); max_principal=0.
    for j in range(1,len(clock)):
        e,q,s,_=law.step(e,q,-x[:,j],DT,np.ones(len(x),bool))
        stress[:,j]=-s[:,0]*AREA_SCALE
        max_principal=max(max_principal,float(np.abs(e).max()))
    # Each successive free-boundary step advances from the preceding state.
    depths=[];now=0.;free=np.zeros(len(x),bool)
    for gap in GAPS:
        for _ in range(round((gap-now)/DT)):
            e,q,_,_=law.step(e,q,np.zeros(len(x)),DT,free)
        depths.append(-.05*e[:,0]);now=gap
    np.savez_compressed(out/'columns.npz',strain=x,force_N=stress,time_s=clock,
                        recovery_gaps_s=GAPS,free_depth_m=np.stack(depths,axis=-1))
    dump(out/'receipt.json',dict(id=key,material=m,parameter_sha256=identity(m),seed=863000+m,
          source='tm02.s1_material.ReferenceColumns',support_paths=8,query_paths=24,
          dt_s=DT,closed_displacement_steps=32*(len(clock)-1),zero_stress_steps=32*round(now/DT),
          minimum_force_N=float(stress.min()),max_abs_principal_strain=max_principal,
          native_mixed_boundary='prescribed uniaxial strain then zero normal stress',
          robot_steps=0,training_used=0))

def fit():
    import torch
    out=ROOT/'work/w63/jobs/a-spectrum-forecast';out.mkdir(parents=True,exist_ok=True)
    paths={m:ROOT/f'work/w63/jobs/a-columns-{m}/columns.npz' for m in sum([specimens()[key] for key in ('train','development')],[])}
    al=TAU/(TAU+DT)
    rows={}; fits={}; energy={}
    for m,p in paths.items():
        with np.load(p) as z:x=z['strain'];y=z['force_N']
        memory=np.zeros((len(x),len(TAU))); rows_m=np.empty((*x.shape,len(TAU)+1))
        for j in range(x.shape[1]):
            memory=al*memory+(1-al)*x[:,j,None]
            rows_m[:,j,0]=x[:,j];rows_m[:,j,1:]=x[:,j,None]-memory
        coeff=nnls(rows_m[:8].reshape(-1,7),y[:8].ravel()/AREA_SCALE)[0]
        rows[m]=(x[8:],y[8:],rows_m[8:]);fits[m]=coeff
    prior=np.mean([fits[m] for m in specimens()['train']],axis=0)
    device=torch.device('cuda')
    start=time.perf_counter()
    scores=[];raw={}
    tensor=lambda a:torch.as_tensor(a,device=device,dtype=torch.float64)
    for m in specimens()['development']:
        x,y,feat=(tensor(a) for a in rows[m]); coeff=tensor(fits[m])
        # Energy change if a nominal spectrum is replaced after support at fixed state.
        d=np.asarray(fits[m])-prior
        energy[m]=float((.5*rows[m][2][0,0]**2*d).sum())
        origins=torch.arange(1,x.shape[1]-50,device=device)
        levels=x[:,origins]; ds=levels-x[:,origins-1]
        predictions=[]
        for h in (1,4,10,50):
            a=tensor(al**h)
            # Last causal velocity propagated analytically through all h Maxwell steps.
            gains=tensor(al*(1-al**h)/(1-al))
            forecasts={'hold_last_force':y[:,origins], 'spectrum_hold_position':AREA_SCALE*(
                 levels*coeff[0]+(feat[:,origins,1:]*a*coeff[1:]).sum(-1)),
                 'spectrum_constant_velocity':AREA_SCALE*((levels+h*ds)*coeff[0]+
                 ((feat[:,origins,1:]*a+ds[:,:,None]*gains)*coeff[1:]).sum(-1))}
            target=y[:,origins+h]
            chunk={'truth':target.cpu().numpy()}
            for name,pred in forecasts.items():
                err=pred-target
                scores.append(dict(material=m,horizon_ms=round(h*DT*1000),method=name,
                                   rmse_N=float(err.square().mean().sqrt()),mae_N=float(err.abs().mean()),
                                   trajectories=24,origins_per_trajectory=len(origins)))
                chunk[name]=pred.cpu().numpy()
            for name,arr in chunk.items(): raw[f'm{m}_h{h}_{name}']=arr
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    np.savez_compressed(out/'predictions.npz',**raw)
    dump(out/'receipt.json',dict(id='a-spectrum-forecast',data_sha256={m:hashlib.sha256(p.read_bytes()).hexdigest() for m,p in paths.items()},
        spectrum_coefficients_MPa={m:v.tolist() for m,v in fits.items()},tau_s=TAU.tolist(),model='nonnegative Maxwell NNLS',
        development_metrics=scores,device=torch.cuda.get_device_name(),batch_elapsed_s=elapsed,
        actual_gpu_forecasts=len(raw)*24*len(origins)*3//4,robot_steps=0,training_used=0,
        scope='virgin flat compression coupons; 8 complete support paths, 24 disjoint query paths per material; 4 development materials; no robot benefit claim'))
if __name__=='__main__':
    arg=sys.argv[1]
    fit() if arg=='fit' else original(int(arg))
