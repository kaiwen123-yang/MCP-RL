"""B07 diagnostic, causal-prefix supervised prediction on sealed B05/B06 coupons.

The synthetic pressure transducer and free-surface rangefinder are assumptions.
Every network predicts the same fixed action panel. No policy is updated.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from p02x.resident import FLAGS,head,put,read
from .history_medium import digest
from .soil_test import B05,SHA
from .soil_core import LAWS,TIMES,DEPTH,age,propagate

ROOT=Path.cwd()
ID="P03-dev-B07"
OUT=ROOT/"work/p03"/ID
SRC=ROOT.parent/"MCP-RL-p03-ce85451ff4dc/work/p03/P03-dev-B06"
EXPECTED="53ec14d0f2a0e986d288fd3c8fd9af4aed3ab822d1dffd4cd0d5125b13170893"
ARMS=("geometry_age","free_history","recent640","shared_load","wrong_patch","shuffle")
SEEDS=(73071,73072,73073)
STEPS=320
BATCH=192
MATERIALS=tuple(LAWS)
HELD=("dual_a","dual_b","dual_c","dual_transfer")
LAGS=.002+np.arange(17)*.01
WIDTH=96


def require(x,tag):
    if not x:
        raise ValueError(tag)


def transducer(force,trace):
    # 500 Hz force command measurement proxy. Zero-pad at the beginning,
    # close the last sample at unload, pre-query latency always >=400ms.
    averaged=np.pad(force,((-len(force))%10,0)).reshape(-1,10).mean(1)
    noise=np.random.default_rng(707001+trace).normal(0.,1.,len(averaged))
    return np.maximum(0.,np.round((averaged+noise)*2.)*.5)


def bins64(x):
    return np.array([v.mean() for v in np.array_split(x,64)])


def free_proxy(state,law,delay,trace):
    # Synthetic, rendered height only. Matched records share disturbance
    # draws to prevent independent random noise acting as a history ID.
    z=np.array([age(state,law,delay-s).sum()*DEPTH for s in LAGS])
    perturb=np.random.default_rng(710011+trace).normal(0.,5.e-6,len(z))
    return np.round((z+perturb)*1.e6)/1.e3   # mm with 1 um quantization


def pressure_model(cmd,law,obs,delay):
    # Strong privileged calibration benchmark. Family comes from a separate
    # synthetic plate fit. No true terminal state enters these predictions.
    state,_,_=propagate(np.zeros(4),law,.002,obs,True,0.)
    start=age(state,law,delay)
    n=cmd.shape[1]
    phase=np.arange(1,n+1)/n
    goal=np.sin(np.pi*phase)**2
    y=[]
    for a in cmd:
        _,f,_=propagate(start,law,.16/n,a,False,0.)
        y.append([f.sum()*.16/n,f.max(),np.sqrt(np.mean((f-60*goal)**2)),
                  np.sqrt(np.mean((f-100*goal)**2))])
    return np.array(y)


def extract(name,roster,prior,summary,plates):
    report=summary["results"][name]
    require(report["complete"] and report["synthetic_fit_eligible"],"ineligible material")
    require(digest(B05/(name+".npz"))==report["preparation"]==prior["models_completed"][name]["sha256"],
            "pressure source")
    require(digest(SRC/(name+".npz"))==report["scores_sha256"] and
            digest(SRC/(name+"-fit.json"))==report["fit_sha256"],"targets or calibration")
    params=np.array(read(SRC/(name+"-fit.json"))["inverse_parameters"])
    with np.load(B05/(name+".npz"),allow_pickle=False) as d:
        n=d["lengths"]; p=d["force_N"]; state=d["state"]; valid=d["admitted"]
    with np.load(SRC/(name+".npz"),allow_pickle=False) as d:
        y=np.take(d["scores"][-1,:,:,:,:21,:],[0,1,4,5],axis=-1)
        admit=d["admissible"][:,:,:,:21]
    require(valid.shape==(15,4),"records")
    selected=[]
    for i,length in enumerate(n):
        # No siblings with missing preparation enter this supervised cohort.
        if not valid[i].all():
            continue
        streams=[]
        for v in range(5):
            f=p[i,v,:length]
            require(len(f)>200 and np.all(f>0) and np.all(p[i,v,length:]==0.),"causal pressure")
            streams.append(transducer(f,i))
        for t,delay in enumerate(TIMES):
            require(delay>max(LAGS) and delay>=.4,"strict history cutoff")
            for v,obs in enumerate(streams):
                free=free_proxy(state[i,v],LAWS[name],delay,i)
                recent=np.r_[np.zeros(320),obs,np.zeros(round((delay-.002)*500))][-320:]
                current=np.array([np.log(delay),free[0]])
                series=np.diff(free)
                whole=np.r_[len(obs)/500.,bins64(obs)]
                temporal=np.r_[.64,bins64(recent)]
                model=pressure_model(plates,params,obs,delay)
                selected.append((roster[i],name,int(i),v,t,current,series,temporal,whole,
                    y[t,i,v],admit[t,i,v],model))
    require(len(selected)>=4*5*len(TIMES),"insufficient material coverage")
    return selected


def features(rows,train,test):
    labels=rows[:5]
    parent,law,trace,var,age_index=labels
    require(not set(parent[train])&set(parent[test]) and not set(law[train])&set(law[test])
            and not set(trace[train])&set(trace[test]),"source overlap")
    require("dual_transfer" not in law[train],"transfer material seen")
    current,series,temporal,whole=rows[5:9]
    # A pre-query alternative pressure history at the same geometry and age.
    # Never cross a split for this negative control, never read a donor outcome.
    peer=np.arange(len(trace)).reshape(-1,5)
    peer=np.roll(peer,-1,axis=1).ravel()
    require((trace[peer]==trace).all() and (var[peer]!=var).all() and (age_index[peer]==age_index).all()
            and (law[peer]==law).all() and (train[peer]==train).all(),"counterfactual donor")
    perm=np.arange(len(trace))
    rng=np.random.default_rng(73090)
    for i in np.flatnonzero(train|test):
        pool=np.flatnonzero(train&(age_index==age_index[i])&(parent!=parent[i]))
        require(len(pool)>0,"no donor")
        perm[i]=rng.choice(pool)
    require(train[perm[train|test]].all(),"shuffle used test")
    x=np.stack([np.column_stack([current,v,w]) for v,w in (
        (series*0.,whole*0.),(series,whole*0.),(series,temporal),
        (series,whole),(series,whole[peer]),(series,whole[perm]))])
    return x,peer,perm


def mlp(x,w):
    for j in (0,2,4):
        x=torch.bmm(x,w[j])+w[j+1]
        if j<4:
            x=torch.nn.functional.silu(x)
    return x


def run_models(x,y,train,test,stem,progress):
    xm=x[:,train].mean(1,keepdims=True)
    xd=np.maximum(x[:,train].std(1,keepdims=True),.0001)
    y=y.reshape(len(y),-1)
    ym=y[train].mean(0)
    yd=np.maximum(y[train].std(0),1.e-5)
    X=torch.as_tensor((x-xm)/xd,device="cuda",dtype=torch.float32).repeat(len(SEEDS),1,1)
    Y=torch.as_tensor((y-ym)/yd,device="cuda",dtype=torch.float32)
    tr_idx=torch.as_tensor(np.flatnonzero(train),device="cuda",dtype=torch.long)
    ev_idx=torch.as_tensor(np.flatnonzero(test),device="cuda",dtype=torch.long)
    tr=X.index_select(1,tr_idx); ev=X.index_select(1,ev_idx)
    target=Y.index_select(0,tr_idx)
    seeds=[torch.Generator(device="cpu").manual_seed(s) for s in SEEDS]
    w=[]
    for d,e in ((X.shape[-1],WIDTH),(WIDTH,WIDTH),(WIDTH,y.shape[-1])):
        initial=torch.stack([torch.randn((d,e),generator=g)*(2./d)**.5 for g in seeds])
        wt=initial.repeat_interleave(len(ARMS),dim=0).cuda()
        w.extend([torch.nn.Parameter(wt),torch.nn.Parameter(torch.zeros((len(wt),1,e),device="cuda"))])
    start=w[0].detach().clone()
    opt=torch.optim.AdamW(w,lr=.002,weight_decay=.0001)
    losses=[]
    rng=torch.Generator(device="cuda").manual_seed(7307001)
    for step in range(STEPS):
        ii=torch.randint(target.shape[0],(BATCH,),generator=rng,device="cuda")
        opt.zero_grad(set_to_none=True)
        loss=(mlp(tr[:,ii],w)-target[ii][None,:,:]).square().mean((1,2))
        loss.sum().backward()
        opt.step()
        if (step+1)%80==0 or step==0:
            require(torch.isfinite(loss).all().item(),"nonfinite updates")
            losses.append(loss.detach().cpu().tolist())
            progress("training",step=step+1)
    with torch.no_grad():
        pred=mlp(ev,w)
        delta=(w[0]-start).flatten(1).norm(dim=1)
        require(delta.min().item()>0 and torch.isfinite(pred).all().item(),"unchanged or invalid")
        ckpt=OUT/(stem+".pt")
        with ckpt.open("xb") as f:
            torch.save(dict(weights=[q.detach() for q in w],optimizer=opt.state_dict(),steps=STEPS,
                normalizers=[torch.as_tensor(a) for a in (xm,xd,ym,yd)],generator=rng.get_state(),
                seed_order=SEEDS,arm_order=ARMS,architecture="two SiLU layers",width=WIDTH),f)
        restored=torch.load(ckpt,weights_only=True,map_location="cuda")
        require(torch.equal(mlp(ev,restored["weights"]),pred),"checkpoint replay")
        require(all(int(v["step"].item())==STEPS for v in restored["optimizer"]["state"].values()),"optimizer")
        yhat=pred.cpu().numpy().astype(float)*yd+ym
    return yhat.reshape(len(SEEDS)*len(ARMS),-1,21,4),dict(
        sha256=digest(ckpt),weight_delta=delta.cpu().tolist(),train_loss=losses)


def evaluate(actual,estimated,mask):
    # The true common feasible set is used ONLY in offline paired scoring.
    # Also report the predicted choices on the unrestricted candidate panel.
    require(len(actual)%5==0 and np.isfinite(estimated).all(),"test cohort")
    y=actual.reshape(-1,5,21,4)
    yhat=estimated.reshape(-1,5,21,4)
    good=mask.reshape(-1,5,21)
    dy=y[:,1:]-y[:,:1]
    dp=yhat[:,1:]-yhat[:,:1]
    regrets=[];matched=[];wins=0
    for i,v in np.ndindex(len(y),4):
        common=np.flatnonzero(good[i,0]&good[i,v+1])
        if len(common)<2:
            continue
        for j in (2,3):
            a=y[i,[0,v+1],:,j][:,common]
            b=yhat[i,[0,v+1],:,j][:,common]
            choice=b.argmin(1)
            regret=float(np.mean(a[np.arange(2),choice]-a.min(1)))
            baseline=float(a.mean(0).min()-a.min(1).mean())
            regrets.append(regret)
            matched.append(baseline)
            wins+=int(regret+1.e-9<baseline)
    choice=estimated[:,:,2:4].argmin(1)
    failed=int((~mask[np.arange(len(actual))[:,None],choice]).sum())
    return dict(histories=len(actual),test_actions=len(actual)*21,
        mae=np.mean(abs(estimated-actual),axis=(0,1)).tolist(),
        pair_delta_mae=np.mean(abs(dp-dy),axis=(0,1,2)).tolist(),
        zero_delta_mae=np.mean(abs(dy),axis=(0,1,2)).tolist(),unrestricted_choices=int(choice.size),
        unrestricted_failed=failed,paired_goals=len(regrets),wins_against_best_shared= wins,
        conditional_regret_N=float(np.mean(regrets)) if regrets else None,
        best_shared_regret_N=float(np.mean(matched)) if regrets else None)


def main():
    require(os.getenv("W61_SLOTS") and os.getenv("CODEX_HOOK")=="0","W61")
    require(digest(SRC/"summary.json")==EXPECTED and digest(B05/"summary.json")==SHA,"input digest")
    q=read(SRC/"summary.json"); b=read(B05/"summary.json")
    require(q["source"]=="ce85451ff4dc7c6e8ba73ec12f51c77f9e3c3ba1" and
            q["preparation"]==SHA and digest(B05/"roster.json")==b["roster_sha256"],"lineage")
    require(torch.cuda.is_available(),"CUDA unavailable")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=False,parents=True)
    info=dict(id=ID,source=head(),started=time.time(),pid=os.getpid(),slots=os.environ["W61_SLOTS"],
        preparation=SHA,observations=EXPECTED,seeds=SEEDS,arms=ARMS,steps=STEPS,batch=BATCH,width=WIDTH,
        device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
        input="Assumed pressure-command transducer 500Hz, 1N noise, 0.5N quantization."
              " Free-surface 5um noise and 1um quantization. All last readings <= query-2ms."
              " Common noise draws on matched histories. No latent state, IDs, outcomes or opportunities in features.",
        arm_protocol="Height and age. Add 160ms free height differences. Add unaddressed preceding 640ms pressure."
                     " Replace pressure by full addressed pulse, a cyclic same-trace matched alternate or a"
                     " training-only other-parent pressure pulse at the same age. No spatial localization modeled.",
        targets=["normal impulse Ns","peak N","60N RMSE N","100N RMSE N"],actions=q["actions"][:21],
        split="Held parent and held law both excluded. dual_transfer never trains. Fit statistics on training only.",
        baseline="Physics gets calibrated family parameters plus the same pressure proxy. No query labels."
                 " It has prior material access unavailable to held-law networks.",
        scoring="Native common-set scoring is diagnostic only. Unrestricted failure also scored."
                " Zero pair difference and best common hindsight action benchmark the history claim.",
        registered_fits=4*len(HELD)*len(SEEDS)*len(ARMS),
        real_sensor_calibration=False,formal_training=False,M1=False,M2=False,G1=False,G2=False,G3=False,
        G4=False,G5=False,R1=False,**FLAGS)
    put(OUT/"issued.json",info)
    results={};problems={};records=[]
    def mark(stage,**more):
        put(OUT/"status.json",dict(state=stage,id=ID,valid=len(results)*len(SEEDS)*len(ARMS),
            issues=list(problems),at=time.time(),pid=os.getpid(),**more,**FLAGS))
    roster={r["trace"]:r["parent"] for r in read(B05/"roster.json") if r["trace"] is not None}
    require(len(roster)==15 and len(set(roster.values()))==4,"parents")
    phase=np.arange(1,801)/800.
    plates=np.array([.001*z*np.sin(np.pi*(phase+skew*phase*(1-phase)))**2 for _,z,skew in info["actions"]])
    for name in MATERIALS:
        mark("causal_features",law=name)
        try:
            records.extend(extract(name,roster,b,q,plates))
        except Exception:
            problems[name]=traceback.format_exc()
    require(records,"no training cohort")
    arrays=[np.stack(r) for r in zip(*records)]
    parent,law,trace,var,clock=arrays[:5]
    y,mask,model=arrays[9:12]
    require(np.isfinite(y).all() and np.isfinite(model).all(),"finite targets")
    with (OUT/"cohort.npz").open("xb") as fp:
        np.savez_compressed(fp,parent=parent,law=law,trace=trace,variant=var,clock=clock,
            geometry=arrays[5],free=arrays[6],recent=arrays[7],pressure=arrays[8],truth=y,
            admissible=mask,physics=model)
    for material in HELD:
        for f,held in enumerate(sorted(set(roster.values()))):
            stem=material+"-p"+str(f)
            try:
                train=(parent!=held)&(law!=material)&(law!="dual_transfer")
                test=(parent==held)&(law==material)
                require(train.sum()>=300 and test.sum()>=30 and len(set(parent[train]))==3 and
                    len(set(law[train]))>=3,"held fold support")
                x,neighbor,donor=features(arrays,train,test)
                def progress(stage,**kw):
                    mark(stage,fold=stem,**kw)
                pred,proof=run_models(x,y,train,test,stem,progress)
                metrics=[dict(seed=s,arm=a,**evaluate(y[test],pred[g*len(ARMS)+j],mask[test]))
                    for g,s in enumerate(SEEDS) for j,a in enumerate(ARMS)]
                metrics.append(dict(seed=None,arm="calibrated_model",**evaluate(y[test],model[test],mask[test])))
                path=OUT/(stem+".npz")
                with path.open("xb") as fp:
                    np.savez_compressed(fp,predictions=pred,train=np.flatnonzero(train),test=np.flatnonzero(test),
                                        neighbor=neighbor,shuffle=donor)
                with np.load(path,allow_pickle=False) as check:
                    require(np.array_equal(pred,check["predictions"]),"stored evaluation")
                row=dict(held_parent=str(held),held_law=material,n_train=int(train.sum()),n_test=int(test.sum()),
                    metrics=metrics,checkpoint=proof,prediction_sha256=digest(path))
                put(OUT/(stem+".json"),row)
                results[stem]=row
            except Exception:
                problems[stem]=traceback.format_exc()
    macro={}
    for key in [*HELD,"all"]:
        macro[key]={}
        for arm in (*ARMS,"calibrated_model"):
            vals=[m for r in results.values() if key in ("all",r["held_law"]) for m in r["metrics"] if m["arm"]==arm]
            if not vals:
                continue
            macro[key][arm]=dict(runs=len(vals),
                **{k:np.mean([a[k] for a in vals],axis=0).tolist() for k in ("mae","pair_delta_mae","zero_delta_mae")},
                conditional_regret_N=float(np.mean([m["conditional_regret_N"] for m in vals]))
                    if all(m["conditional_regret_N"] is not None for m in vals) else None,
                fraction_unrestricted_failed=float(np.mean([m["unrestricted_failed"]/m["unrestricted_choices"] for m in vals])))
    count=len(results)*len(SEEDS)*len(ARMS)
    result=dict(info,state="done" if not problems else "partial",ok=bool(results),passed=False,
        valid=count,head_updates=STEPS*count,batched_optimizer_calls=STEPS*len(results),finished=time.time(),
        macro=macro,problems=problems,outcomes={k:digest(OUT/(k+".json")) for k in results},
        cohort_sha256=digest(OUT/"cohort.npz"),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    put(OUT/"summary.json",result)
    mark(result["state"],summary_sha256=digest(OUT/"summary.json"),head_updates=STEPS*count)
    print(json.dumps(dict(valid=count,problems=problems)),flush=True)
    if not results:
        raise SystemExit(2)


if __name__=="__main__":
    main()
