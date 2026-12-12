"""B05 actual pressure preparation and equal free-history controls. No query fitting."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from p02x.resident import FLAGS,head,put,read
from .history_medium import sources,DIGEST,digest
from .soil_core import DT,AREA,DEPTH,LAWS,FIELDS,TIMES,age,permanent,propagate,energy_valid

ID="P03-dev-B05"
OUT=Path.cwd()/"work/p03"/ID
B03=Path("/root/autodl-tmp/MCP-RL-p03-7f4f168049d4/work/p03/P03-dev-B03")
PREDECESSOR="158661c0b27726378792a536c104be4334dd1372627030e322836a57dc955392"
NPAIR=4
SEED=730510


def perturbed(p,law,seed):
    """Diverse smooth pressure proposals preserving impulse and Kelvin moments."""
    t=np.arange(len(p))*DT
    T=len(p)*DT
    x=(t+.5*DT)/T
    basis=np.exp(-.5*((x[:,None]-np.linspace(.02,.98,16))/.05)**2)
    basis*=p[:,None]*(np.sin(np.pi*x)**2)[:,None]
    # F must remain the first measured preparation. Build a null space of
    # linear constraints, then enforce permanent depth by a scalar pressure root.
    A=np.stack([np.ones_like(t),np.exp(t/law[5]),np.exp(t/law[6])])
    _,_,V=np.linalg.svd(A@basis,full_matrices=True)
    rng=np.random.default_rng(seed)
    D=(rng.normal(size=(96,13))@V[3:])@basis.T
    D=np.concatenate([D,-D])
    scale=np.max(np.abs(D)/(.4*p),axis=1)
    scale=np.maximum(scale,np.max(D/(110.-p),axis=1))
    slope=np.diff(np.r_[0.,p,0.])
    wind=1.1*np.max(abs(slope))
    derivative=np.diff(np.pad(D,((0,0),(1,1))),axis=1)
    scale=np.maximum(scale,np.max(derivative/(wind-slope),axis=1))
    scale=np.maximum(scale,np.max(-derivative/(wind+slope),axis=1))
    return p+(.999*D/scale[:,None])


def pairs(p,law,seed):
    trial=perturbed(p,law,seed)
    aim=permanent(p[None,:],law)[0]
    diff=permanent(trial,law)-aim
    pos=np.flatnonzero(diff>1.e-9)
    neg=np.flatnonzero(diff<-1.e-9)
    sets=[]
    # Fixed proposal order. A bracket and the input variation are the only
    # selection criteria. Never select using reload responses or latent gaps.
    for i in range(min(len(pos),len(neg),32)):
        right,left=trial[pos[i]],trial[neg[i]]
        for _ in range(42):
            mid=(left+right)*.5
            if permanent(mid[None,:],law)[0]>aim:
                right=mid
            else:
                left=mid
        rms=float(np.sqrt(np.mean((mid-p)**2)))
        if rms<1. or any(np.sqrt(np.mean((mid-prev)**2))<1. for prev in sets):
            continue
        sets.append(mid)
        if len(sets)>=NPAIR:
            break
    return sets,dict(positive=int(len(pos)),negative=int(len(neg)),admitted=len(sets))


def free_series(states,law):
    leads=np.arange(0,161,2)*.001
    x=np.stack([np.stack([age(states,law,delay-lag) for lag in leads]) for delay in TIMES])
    z=x.sum(-1)*DEPTH
    v=-(x[...,2]/law[5]+x[...,3]/law[6])*DEPTH
    return z,v


def pressure_block(model,law,paths,first,progress):
    rows=[]; meta=[]
    cap=1+NPAIR
    n=max(len(p) for p,d in paths)
    f=np.zeros((len(paths),cap,n))
    onset=np.zeros((len(paths),cap),bool)
    initial=np.zeros((len(paths),cap,4))
    energy=np.zeros((len(paths),cap,len(FIELDS)))
    shear=np.zeros((len(paths),n,2))
    lengths=np.array([len(p) for p,d in paths])
    for trace,(p,xy) in enumerate(paths):
        progress(trace,len(rows))
        shear[trace,:len(p)]=xy
        alts,counts=pairs(p,law,SEED+trace)
        meta.append(counts)
        for j,cmd in enumerate([p,*alts]):
            state,z,book=propagate(np.zeros(4),law,DT,cmd,True,0.)
            if not energy_valid(book):
                raise ArithmeticError("work, loss or compression")
            if (np.any(cmd<=0.) or np.max(cmd)>110. or
                    np.max(abs(np.diff(np.r_[0.,cmd,0.])))>1.1*np.max(abs(np.diff(np.r_[0.,p,0.])))+1e-9):
                raise ArithmeticError("pressure, slew or unload clock")
            if j==0 and first is not None:
                # Original release is recovered from its pressure history only.
                check=age(state,law,.4)
                if np.max(abs(check[[0,2,3]]-first[trace]))>1e-10:
                    raise ArithmeticError("B03 state lineage")
            f[trace,j,:len(p)]=cmd
            onset[trace,j]=True
            initial[trace,j]=state
            energy[trace,j]=book
        for index in range(1,cap):
            row=dict(trace=trace,variant=index,pressure_steps=len(p),duration_s=len(p)*DT,
                admitted=False)
            if not onset[trace,index]:
                rows.append(dict(row,reason="no pressure bracket or input separation"))
                continue
            variant=f[trace,index,:len(p)]
            dz,dv=free_series(initial[trace,[0,index]],law)
            height=float(abs(np.diff(dz,axis=2)).max())
            speed=float(abs(np.diff(dv,axis=2)).max())
            area=float(abs((variant-p).sum()*DT))
            # Independent discretization check. The same old measured pressure
            # is held for two equal half steps. No temporal interpolation.
            fine,_,book=propagate(np.zeros(4),law,DT*.5,np.repeat(variant,2),True,0.)
            step=float(abs(fine-initial[trace,index]).max())
            good=bool(height<=1.e-9 and speed<=1.e-8 and area<=1.e-8 and step<=1.e-9 and energy_valid(book))
            rows.append(dict(row,admitted=good,reason=None if good else "clock, energy or matching tolerance",
                height_max_m=height,free_speed_max_m_s=speed,impulse_error_Ns=area,
                halfstep_max_strain_error=step,force_rms_change_N=float(np.sqrt(np.mean((p-variant)**2))),
                peak_source_N=float(p.max()),peak_variant_N=float(variant.max()),
                split_depth_change_m=float(DEPTH*(initial[trace,index,0]-initial[trace,0,0]))))
    mask=np.asarray([r["admitted"] for r in rows]).reshape(len(paths),NPAIR)
    data=dict(force_N=f,xy_increment_m=shear,lengths=lengths,prepared=onset,
              admitted=mask,state=initial,energy=energy)
    file=OUT/(model+".npz")
    with file.open("xb") as stream:
        np.savez_compressed(stream,**data)
    with np.load(file,allow_pickle=False) as q:
        if any(not np.array_equal(q[k],v) for k,v in data.items()):
            raise ValueError("source readback")
    put(OUT/(model+".json"),dict(matches=rows,brackets=meta))
    accepted=[r for r in rows if r["admitted"]]
    return dict(attempts=len(rows),matched=len(accepted),missing=len(rows)-len(accepted),
        by_trace=mask.sum(axis=1).tolist(),max_balance_error_J=float(abs(energy[...,-1]).max()),
        max_split_change_m=max((abs(r["split_depth_change_m"]) for r in accepted),default=None),
        max_height_error_m=max((r["height_max_m"] for r in accepted),default=None),
        max_speed_error_m_s=max((r["free_speed_max_m_s"] for r in accepted),default=None),
        max_impulse_error_Ns=max((r["impulse_error_Ns"] for r in accepted),default=None),
        sha256=digest(file),records=digest(OUT/(model+".json")))


def main():
    if os.getenv("CODEX_HOOK")!="0" or not os.getenv("W61_SLOTS"):
        raise RuntimeError("W61 lease required")
    OUT.mkdir(exist_ok=False,parents=True)
    info=dict(id=ID,source=head(),started=time.time(),pid=os.getpid(),slots=os.environ["W61_SLOTS"],
        **FLAGS,parent_sha256=PREDECESSOR,rr_sha256=DIGEST,models=LAWS,ages_s=TIMES.tolist(),seed=SEED,
        pressure_clock_s=DT,nominal_area_m2=AREA,depth_m=DEPTH,alternatives=NPAIR,
        state_fields=["instantaneous_set","rate_dependent_set","kelvin_1","kelvin_2"],energy_fields=FIELDS,
        law_fields=["E","Y","H","J1","J2","tau1","tau2","Yv","Hv","tau_v"],
        mechanism="Serial instantaneous cap plus optional one-sided Kelvin compaction."
          " dh/dt=max(0,(p-Yv)/Hv-h)/tau_v. Both irreversible strains enter surface depth."
          " Constant-pressure exact holds and nonnegative losses. No shear-induced normal term.",
        protocol="P01 first zero-bounded RR pulse. Preserve duration, impulse and both free relaxation moments."
          " Match total permanent depth by 42 pressure bisections, not by changing the bed state."
          " <=110N, pointwise +/-40%, peak per-step slew <=1.1x source. >=1N waveform RMS separation."
          " For each age, preceding 160ms every 2ms: height <=1nm and free speed <=1e-8m/s."
          " Impulse <=1e-8Ns, half-step disagreement <=1e-9 strain. Missing cases retained.",
        scope="Pressure-control reachability on fixed test disk. Robot, slip, measured sensor and real soil unvalidated.",
        next="Independent query, synthetic fit, and held-out action tests for admissible pairs only.",
        calibration_real=False,formal_training=False,M1=False,M2=False,G1=False,G2=False,G3=False,G4=False,G5=False,R1=False)
    put(OUT/"issued.json",info)
    if digest(B03/"summary.json")!=PREDECESSOR:
        raise ValueError("B03 source identity")
    parent=read(B03/"summary.json")
    paths,roster=sources()
    if len(paths)!=15 or roster!=read(B03/"roster.json") or digest(B03/"roster.json")!=parent["roster_sha256"]:
        raise ValueError("changed P01 pulse identity")
    put(OUT/"roster.json",roster)
    results={}; errors={}
    for name,params in LAWS.items():
        def progress(trace,processed):
            put(OUT/"status.json",dict(id=ID,state="preparing",model=name,trace=trace,processed=processed,
                valid=len(results),issues=list(errors),at=time.time(),**FLAGS))
        try:
            first=None
            if name in ("cap_geometry_only","cap_fast","cap_slow"):
                p=B03/(name+".npz")
                if digest(p)!=parent["results"][name]["file_sha256"]:
                    raise ValueError("original anchor changed")
                with np.load(p,allow_pickle=False) as d:
                    first=d["states"][::12,0]
            result=pressure_block(name,np.array(params),paths,first,progress)
            results[name]=result
            put(OUT/(name+"-result.json"),result)
        except Exception:
            errors[name]=traceback.format_exc()
    result=dict(info,ok=bool(results),passed=False,state="done" if not errors else "partial",
        roster_sha256=digest(OUT/"roster.json"),valid=len(results),models_completed=results,issues=errors,
        registered=15*NPAIR*len(LAWS),admitted=sum(r["matched"] for r in results.values()),
        finished=time.time())
    put(OUT/"summary.json",result)
    put(OUT/"status.json",dict(id=ID,state=result["state"],valid=len(results),admitted=result["admitted"],
        issues=list(errors),summary_sha256=digest(OUT/"summary.json"),**FLAGS))
    print(json.dumps(result),flush=True)
    if not results:
        raise SystemExit(2)


if __name__=="__main__":
    main()
