"""B06. Sealed B05 histories, independent synthetic plate inverse and support tests."""
import json,os,time,traceback
from pathlib import Path
import numpy as np
from numba import njit
from p02x.resident import FLAGS,head,put,read
from .history_medium import digest,PLATES
from .history_medium_law import shear
from .soil_core import AREA,DEPTH,DT,LAWS,TIMES,age,propagate,energy_valid
from .soil_panel import B03,PREDECESSOR
from .soil_calibrate import fit,held_native

ID="P03-dev-B06"
OUT=Path.cwd()/"work/p03"/ID
B05=Path("/root/autodl-tmp/MCP-RL-p03-4af6071a63aa/work/p03/P03-dev-B05")
SHA="582363dab64a16f1f3da94ccda8b51bbf4f696c736b98bc399778a25f1cc625f"
LEVELS=[(200,16),(200,32),(100,32),(100,64),(50,64)]
FIELDS=["impulse_Ns","peak_N","span_1N_s","max_strain","RMSE_60N_N","RMSE_100N_N","bin_peak_N"]
ACT=[*PLATES,("sphere",8.,0.),("relative_sphere",4.,0.)]


def save(name,**kw):
    path=OUT/(name+".npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream,**kw)
    with np.load(path,allow_pickle=False) as packet:
        if any(not np.array_equal(packet[k],x) for k,x in kw.items()):
            raise ArithmeticError("readback mismatch")
    return digest(path)


@njit
def tests(initial,law,step,rings,cmd,goal):
    n=len(cmd[0])
    Y=np.zeros((len(initial),23,7))
    bins=np.zeros((len(initial),23,200))
    book=np.zeros((len(initial),23,8))
    loads=np.zeros((len(initial),2))
    for k in range(len(initial)):
        start=initial[k]
        h=DEPTH*start.sum()
        for q in range(2):
            end,z,work=propagate(start,law,step,goal*(60.+40.*q),True,0.)
            loads[k,q]=z.max()-h
            if work[0]>=.35 or abs(work[7])>1.e-9 or work[1]<-1.e-7:
                raise ArithmeticError("force control")
        for a in range(23):
            f=np.zeros(n)
            nr=rings if a>=21 else 1
            for j in range(nr):
                sag=0.
                if nr>1:
                    sag=.022-np.sqrt(.022**2-AREA/np.pi*(j+.5)/nr)
                end,y,work=propagate(start,law,step,cmd[a],False,sag-(h if a==22 else 0.))
                book[k,a,0]=max(book[k,a,0],work[0])
                book[k,a,1]=min(book[k,a,1],work[1])
                for w in range(2,8):
                    book[k,a,w]+=work[w]/nr
                f+=y/nr
            # Outer virgin annulus if a relative probe reaches the disk edge.
            if a==22 and .004+h>.022-np.sqrt(.022**2-AREA/np.pi):
                for j in range(nr):
                    r2=AREA/np.pi+(.022**2-AREA/np.pi)*(j+.5)/nr
                    sag=.022-np.sqrt(.022**2-r2)
                    ratio=(np.pi*.022**2-AREA)/AREA/nr
                    end,y,work=propagate(np.zeros(4),law,step,cmd[a],False,sag-h)
                    book[k,a,0]=max(book[k,a,0],work[0])
                    book[k,a,1]=min(book[k,a,1],work[1])
                    for w in range(2,8):
                        book[k,a,w]+=work[w]*ratio
                    f+=y*ratio
            run=0
            best=0
            for i in range(n):
                run=run+1 if f[i]>=1. else 0
                best=max(best,run)
                bins[k,a,i//(n//200)]+=f[i]/(n//200)
            Y[k,a,0]=f.sum()*step
            Y[k,a,1]=f.max()
            Y[k,a,2]=max(0,best-1)*step
            Y[k,a,3]=book[k,a,0]
            Y[k,a,4]=np.sqrt(np.mean((f-60.*goal)**2))
            Y[k,a,5]=np.sqrt(np.mean((f-100.*goal)**2))
            Y[k,a,6]=bins[k,a].max()
    return Y,bins,book,loads


def panel(data,law,progress):
    idx=np.argwhere(data["prepared"])
    if len(idx)==0:
        raise ValueError("no histories")
    available=np.zeros((len(TIMES),len(data["lengths"]),5),bool)
    available[:,idx[:,0],idx[:,1]]=True
    start=data["state"][idx[:,0],idx[:,1]]
    states=np.concatenate([age(start,law,t) for t in TIMES])
    ys=[]; bs=[]; loads=[]; audit=[]
    for us,nr in LEVELS:
        progress("force_queries",us=us,rings=nr)
        dt=us*1.e-6
        phase=np.arange(1,round(.16/dt)+1)*dt/.16
        cmd=np.array([.001*z*np.sin(np.pi*(phase+s*phase*(1-phase)))**2 for _,z,s in ACT])
        y,b,w,f=tests(states,law,dt,nr,cmd,np.sin(np.pi*phase)**2)
        if not (np.isfinite(y).all() and np.isfinite(f).all() and energy_valid(w)
                and np.min(b)>=0. and np.allclose(b.sum(-1)*.0008,y[...,0],rtol=1.e-9,atol=1.e-10)):
            raise ArithmeticError("load or energy")
        for records,obs in ((ys,y),(bs,b),(loads,f),(audit,w)):
            x=np.zeros((*available.shape,*obs.shape[1:]))
            x[available]=obs
            records.append(x)
    return np.array(ys),np.array(bs),np.array(loads),np.array(audit)


def negative(name,data,legacy):
    # B05 matched states for these single-cap laws have no remaining degree of
    # freedom. Use the B03 response only after verifying state equivalence.
    path=B03/(name+".npz")
    if digest(path)!=legacy["results"][name]["file_sha256"]:
        raise ValueError("B03 response identity")
    with np.load(path,allow_pickle=False) as d:
        before=d["states"][::2,0].reshape(15,6,3).transpose(1,0,2)
        current=np.stack([age(data["state"],LAWS[name],t) for t in TIMES])
        if not np.allclose(current[:,:,:,[0,2,3]],before[:,:,None,:],rtol=0,atol=1e-10):
            raise ValueError("single-cap histories remain distinct")
        y=d["values"][[0,1,3,4,5]][:,::2,0][:,:,[*range(21),22,23]][:,:,:,[0,1,2,4,13,14,3]]
        y=y.reshape(5,15,6,23,7).transpose(0,2,1,3,4)
        load=d["load"][[0,1,3,4,5]][:,::2,0,:,0].reshape(5,15,6,2).transpose(0,2,1,3)
    return np.repeat(y[:,:,:,None],5,3),np.repeat(load[:,:,:,None],5,3)


def stable(y,bins):
    ok=np.ones(y.shape[1:-1],bool)
    errors=[]
    for n in range(len(LEVELS)-1):
        a,b=y[n],y[n+1]
        cols=[abs(a[...,j]-b[...,j])/np.maximum(b[...,j],1e-4 if j==0 else .1) for j in (0,1,6)]
        if bins is not None:
            cols.append(np.linalg.norm(bins[n]-bins[n+1],axis=-1)/np.maximum(
                np.linalg.norm(bins[n+1],axis=-1),.1))
        diff=np.maximum.reduce(cols)
        ok&=diff<=.05
        errors.append(dict(max_relative=[float(x.max()) for x in cols],exceeds=int((diff>.05).sum())))
    ok &= ((y[...,0]>1e-4)&(y[...,1]<=110.)&(y[...,2]>=.04-1e-12)&(y[...,3]<.35)).all(0)
    return ok,errors


def rank(data,y,b,load):
    mask,errors=stable(y,b)
    mask &= data["prepared"][None,:,:,None]
    out=[]
    for t,age_s in enumerate(TIMES):
        for trace,alternative in np.argwhere(data["admitted"]):
            peer=alternative+1
            pair=y[:,t,trace][:,[0,peer]]
            common=mask[t,trace,0]&mask[t,trace,peer]
            row=dict(trace=int(trace),variant=int(peer),age_s=float(age_s),signals={},orders=[])
            for slot,label in ((12,"plate6"),(21,"sphere8"),(22,"relative_sphere4")):
                imp=pair[:,:,slot,0]
                rel=imp[:,1]/np.maximum(imp[:,0],1.e-4)-1.
                row["signals"][label]=dict(eligible=bool(common[slot]),
                    above_5pct=bool(common[slot] and ((rel>=.05).all() or (rel<=-.05).all())),
                    signed_fraction=float(rel[-1]) if min(imp[-1])>1e-4 else None)
            row["force_control_change_m"]=(load[-1,t,trace,peer]-load[-1,t,trace,0]).tolist()
            active=np.flatnonzero(common[:21])
            row["candidates"]=active.tolist()
            if len(active)>=2:
                for j,goal in enumerate((60,100)):
                    score=pair[:,:,active,4+j]
                    best=score.argmin(-1)
                    a,c=map(int,best[-1])
                    margins=np.stack([score[:,0,c]-score[:,0,a],score[:,1,a]-score[:,1,c]])
                    delta=score[:,:,:,None]-score[:,:,None,:]
                    flips=np.all((delta[:,0]>1.)&(delta[:,1]<-1.),axis=0)
                    avg=score[-1].mean(0)
                    row["orders"].append(dict(target_N=goal,best=active[best[-1]].tolist(),
                        best_common=int(active[avg.argmin()]),best_changed=bool(a!=c),
                        winner_margin_N=float(margins.min()),winner_robust=bool(a!=c and
                        (best==best[-1]).all() and margins.min()>1.),
                        comparisons=len(active)*(len(active)-1)//2,robust_pairs=int(flips.sum()),
                        regret_N=float(avg.min()-score[-1].min(1).mean())))
            out.append(row)
    summary=[]
    for t in TIMES:
        group=[r for r in out if r["age_s"]==t]
        cases=[o for r in group for o in r["orders"]]
        summary.append(dict(age_s=float(t),pairs=len(group),eligible_goals=len(cases),
            opportunities=sum(q["winner_robust"] for q in cases),winner_change=sum(q["best_changed"] for q in cases),
            comparisons=sum(q["comparisons"] for q in cases),flips=sum(q["robust_pairs"] for q in cases),
            max_regret_N=max((q["regret_N"] for q in cases),default=None),
            max_extra_depth_delta_mm=max((abs(r["force_control_change_m"][1])*1.e3 for r in group),default=None),
            eligible={p:sum(r["signals"][p]["eligible"] for r in group)
                      for p in ("plate6","sphere8","relative_sphere4")},
            above_5pct={p:sum(r["signals"][p]["above_5pct"] for r in group)
                      for p in ("plate6","sphere8","relative_sphere4")}))
    return mask,out,summary,errors


def drag(data,direction):
    # Preserve historical anchor counts. Only new force histories are simulated.
    checked=[]
    for i,j in np.argwhere(data["admitted"]):
        n=data["lengths"][i]
        p=data["force_N"][i,j+1,:n]
        xy=data["xy_increment_m"][i,:n]
        raw=np.stack([shear(p,xy,TIMES,.005,4.,r) for r in (1,2,4)])
        checked.append(np.stack([direction[i],raw]))
    if not checked:
        raise ValueError("no paired shear histories")
    vals=np.asarray(checked)
    w=vals[...,2]
    C=.5*(w[...,0,0]+w[...,1,1]-w[...,0,1]-w[...,1,0])
    mirror=float(np.max(abs(w[...,0,0]-w[...,1,1])))
    if (mirror>1.e-9 or abs(C[...,1]).max()>1.e-9 or vals[...,9].min()<-1.e-12
            or abs(vals[...,2]+vals[...,7]).max()>1.e-10 or not np.isfinite(vals).all()):
        raise ArithmeticError("shear invariants")
    return vals,dict(pairs=len(checked),mirror_error_J=mirror,zero_beta_interaction_J=float(abs(C[...,1]).max()),
        max_change_same_shear_history_J=float(abs(C[:,1]-C[:,0]).max()),
        max_pressure_clock_error_Ns=float(abs(vals[...,4]-8.).max()),
        maximum_step_effect_J=float(np.ptp(w,axis=2).max()))


def main():
    if not os.getenv("W61_SLOTS") or os.getenv("CODEX_HOOK")!="0":
        raise RuntimeError("W61 required")
    if digest(B05/"summary.json")!=SHA or digest(B03/"summary.json")!=PREDECESSOR:
        raise ValueError("predecessor identity")
    old=read(B03/"summary.json")
    prior=read(B05/"summary.json")
    OUT.mkdir(exist_ok=False,parents=True)
    info=dict(id=ID,source=head(),pid=os.getpid(),slots=os.environ["W61_SLOTS"],started=time.time(),
        preparation=SHA,original=PREDECESSOR,fields=FIELDS,actions=ACT,levels_us_rings=LEVELS,
        axes="level,age,trace,pressure index,action,metric. pressure 0 is original. 1..4 independently prepared.",
        levels="200/100/50 us. 16/32/64 equal-area annuli for spheres only. Plates uniform.",
        controls="Single-cap outcomes reuse B03 anchors after verifying equivalent full state."
                 " No duplicated support simulations. Pressure-calibration data are synthetic and exact.",
        criterion="Both histories at all levels: impulse>1e-4Ns, peak<=110N, >=1N for 40ms,"
                  " strain<.35, adjacent relative force differences <=5%. Plate action pair and winner"
                  " changes require >1N tracking RMSE margins on both histories and every level.",
        drag="Mirrored RR belt motion, actual new normal pressure histories. Reuse old 5mm/4s anchor."
             " beta=-.25/0/.25, positive/negative/none pre-shear vs +/- query. No shear feedback to normal state.",
        fit="Inverse from independent synthetic plate exposures. Held depth max <=10um and full active rank."
            " Perfect model form assumed. No field calibration. Training permitted only as diagnostic.",
        formal_training=False,calibration_real=False,M1=False,M2=False,G1=False,G2=False,G3=False,
        G4=False,G5=False,R1=False,**FLAGS)
    put(OUT/"issued.json",info)
    reports={};errors={}
    try:
        if digest(B03/"direction.npz")!=old["results"]["direction"]["file"]:
            raise ValueError("anchor shear")
        with np.load(B03/"direction.npz",allow_pickle=False) as packet:
            direction=packet["raw"][4]
    except Exception:
        errors["shear_input"]=traceback.format_exc()
        direction=None
    for name,params in LAWS.items():
        def progress(stage,**extra):
            put(OUT/"status.json",dict(id=ID,state=stage,at=time.time(),valid=len(reports),
                issues=list(errors),model=name,**extra,**FLAGS))
        try:
            progress("predecessor")
            src=prior["models_completed"][name]
            if (list(params)!=prior["models"][name] or digest(B05/(name+".npz"))!=src["sha256"]
                    or not src["matched"]):
                raise ValueError("no eligible preparation or source mismatch")
            with np.load(B05/(name+".npz"),allow_pickle=False) as a:
                data={k:a[k] for k in a.files}
            law=np.array(params)
            report=dict(preparation=src["sha256"],synthetic_fit_eligible=False)
            try:
                progress("calibration")
                calib=fit(law)
                calib.update(held_native(calib,data))
                put(OUT/(name+"-fit.json"),calib)
                report.update(synthetic_fit_eligible=bool(calib["fit_eligible"] and
                    calib["max_component_mismatch"]<1.e-5),fit_sha256=digest(OUT/(name+"-fit.json")))
            except Exception:
                errors[name+"-fit"]=traceback.format_exc()
            if direction is not None:
                try:
                    progress("shear")
                    shear_values,measure=drag(data,direction)
                    report["shear"]=dict(**measure,sha256=save(name+"-shear",raw=shear_values))
                except Exception:
                    errors[name+"-shear"]=traceback.format_exc()
            if name.startswith("cap_"):
                y,f=negative(name,data,old)
                b=None
                work=np.empty((0,))
                report["reuse"]="B03 under full-state equivalence"
            else:
                y,b,f,work=panel(data,law,progress)
                report["max_balance_error_J"]=float(abs(work[...,7]).max())
                report["max_endpoint_bias_J"]=float(abs(work[...,6]).max())
            mask,rows,summary,checks=rank(data,y,b,f)
            put(OUT/(name+".json"),rows)
            report.update(by_age=summary,checks=checks,rows_sha256=digest(OUT/(name+".json")),
                scores_sha256=save(name,scores=y,load=f,work=work,admissible=mask,
                    bins=b[-1] if b is not None else np.empty((0,))),
                complete=bool(np.isfinite(y).all() and np.isfinite(f).all()))
            put(OUT/(name+"-result.json"),report)
            reports[name]=report
        except Exception:
            errors[name]=traceback.format_exc()
    result=dict(info,ok=bool(reports),passed=False,valid=len(reports),results=reports,issues=errors,
        state="done" if not errors else "partial",finished=time.time())
    put(OUT/"summary.json",result)
    put(OUT/"status.json",dict(id=ID,state=result["state"],valid=len(reports),summary_sha256=digest(OUT/"summary.json"),
        issues=list(errors),**FLAGS))
    print(json.dumps(dict(valid=len(reports),issues=errors)),flush=True)
    if not reports:
        raise SystemExit(2)


if __name__=="__main__":
    main()
