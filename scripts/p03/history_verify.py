"""Independent B03 audit of stored signals and constitutive identities, no new physics."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import time
import numpy as np
from p02x.resident import FLAGS,head,put,read

ID="P03-dev-B03-verify-r1"
OUT=Path.cwd()/"work/p03"/ID
BASE=Path("/root/autodl-tmp")
P=BASE/"MCP-RL-p03-7f4f168049d4/work/p03/P03-dev-B03"
RR=BASE/"MCP-RL-p02x-a6abc1fd87f6/work/p02x/rr5k.npz"
SHA="158661c0b27726378792a536c104be4334dd1372627030e322836a57dc955392"
AGES=[.4,.9,1.8,4.,8.,16.5]
ALT=["duration_x3","two_native_pulses_100ms_gap"]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def limits(x):
    v=np.asarray(x,float)
    return [float(a) for a in (v.min(),np.median(v),v.max())] if v.size else None


def intervals(signal,cut):
    m=np.r_[0,(signal>=cut).astype(int),0]
    return np.flatnonzero(np.diff(m)!=0).reshape(-1,2)


def identify(roster):
    found={}; labels={}; details={}
    with np.load(RR,allow_pickle=False) as z:
        assert set(z.files)=={r["record"] for r in roster} and len(roster)==22
        for item in roster:
            name=item["record"]
            m=z[name].astype(float)
            assert np.array_equal(np.rint(m[:,0]*5000),np.arange(35001,45001))
            t=m[:,6]
            span=intervals(t,np.nextafter(0.,1.))
            a,b=next((int(i),int(j)) for i,j in span if j-i>=201 and i and j<len(t)
                     and t[i-1]==0 and t[j]==0.)
            assert [a,b]==[item["first"],item["stop_exclusive"]]
            f=t[a:b].copy()
            sig=hashlib.sha256(f.tobytes()).hexdigest()
            assert item["normal_sha256"]==sig
            idx=item["trace"]
            if idx in found:
                assert np.array_equal(found[idx],f)
            found[idx]=f
            labels.setdefault(idx,[]).append(name)
            active=intervals(f,1.)
            longest=int(np.max(active[:,1]-active[:,0]))
            details[idx]=dict(trace=idx,records=labels[idx],sha256=sig,parent=item["parent"],
                ticks=len(f),positive_s=len(f)/5000,peak_N=float(f.max()),impulse_Ns=float(f.sum()/5000),
                native_duration_above1N_s=float((f>=1.).sum()/5000),
                native_longest_1N_span_s=(longest-1)/5000,segments_1N=len(active),
                tail_sub1N_s=float((len(f)-active[-1,1])/5000))
    assert len(found)==len({r["sha256"] for r in details.values()})==15
    return found,details


def kelvin_moments(f,age,mode,amplitude):
    # Closed form over a piecewise constant stress record. No controller,
    # probe integration, trajectory generation or state substitution.
    duration=(3. if mode==ALT[0] else 1.)/5000
    times=duration*np.arange(len(f)-1,-1,-1,dtype=float)
    p=f*1000.*amplitude
    result=[max(0.,float(p.max()-60000.))/1.2e6]
    for tau,j in [(2.,1.e-6),(16.,.5e-6)]:
        coeff=j*(-np.expm1(-duration/tau))*np.exp(-age/tau)
        if mode==ALT[1]:
            coeff*=1.+np.exp(-(duration*len(f)+.1)/tau)
        result.append(float(coeff*np.dot(p,np.exp(-times/tau))))
    return np.asarray(result)


def load_check(row,state,f):
    age,alt= row["age_s"],row["preparation"]
    amp=row["applied_amplitude"]
    assert row["matched"] and row["within_range"] and amp==row["target_amplitude"]
    assert 0.<amp*f.max()<=110.
    expected=np.stack([kelvin_moments(f,age,None,1.),kelvin_moments(f,age,alt,amp)])
    error=float(abs(expected-state[:2]).max())
    assert error<1.e-11 and np.all(state[2:]==0)
    dz=(expected[1]-expected[0])*50000.
    assert abs(dz.sum())<.001
    lag=amp*f
    duration=3.*len(f)/5000 if alt==ALT[0] else 2.*len(f)/5000+.1
    impulse=float(lag.sum()*(3. if alt==ALT[0] else 2.)/5000)
    return dict(trace=row["trace"],age_s=age,preparation=alt,amplitude=amp,
        duration_s=duration,alternative_peak_N=float(lag.max()),alternative_impulse_Ns=impulse,
        impulse_ratio=float(impulse/(f.sum()/5000)),strain_error=error,
        common_depth_mm=float(expected[0].sum()*50.),signed_components_um=dz.tolist(),
        free_depth_delta_um=float(dz.sum()),
        free_rate_delta_um_s=float(-dz[1]/2.-dz[2]/16.),
        free_depth_delta_80ms_before_um=float(dz@[1.,np.exp(.08/2),np.exp(.08/16)]))


def ranking(y,bins,row,goal):
    common=(y[:,:2,:21,0]>1e-4)&(y[:,:2,:21,1]<=110.)&(y[:,:2,:21,2]>=.04-1e-12)&(y[:,:2,:21,4]<.35)
    ids=np.flatnonzero(common.all((0,1)))
    assert ids.tolist()==row["common_actions"]
    score=y[:,:2,:,13+int(goal==100)]
    value=score[:,:,ids]
    best=ids[value.argmin(2)]
    a,b=map(int,best[-1])
    stable=bool(a!=b and np.all(best==best[-1]))
    x=score[:,0,b]-score[:,0,a]
    z=score[:,1,a]-score[:,1,b]
    margin=float(min(x.min(),z.min()))
    shortest=value[-1].mean(0)
    mean_best=float(np.min(shortest))
    oracle=float(np.mean(np.min(value[-1],axis=1)))
    actual=[]
    for i,j in itertools.combinations(ids,2):
        gap=score[:,:,i]-score[:,:,j]
        if (np.all(gap[:,0]>1.) and np.all(gap[:,1]<-1.)) or (
                np.all(gap[:,1]>1.) and np.all(gap[:,0]<-1.)):
            # Re-score the saved 0.8 ms bins independently as a sensitivity
            # check. The original endpoint is the unbinned native RMSE.
            clock=np.arange(1,3201)/3200.
            g=(goal*np.sin(np.pi*clock)**2).reshape(200,16).mean(1)
            rmse=np.sqrt(((bins[:2]-g)**2).mean(-1))
            actual.append(dict(indices=[int(i),int(j)],gap_N=gap.tolist(),
                binned_gap_N=(rmse[:,i]-rmse[:,j]).tolist(),
                both_nonwinners=bool(not np.isin(best,[i,j]).any())))
    original=next(o for o in row["orders"] if o["goal_N"]==goal)
    assert [v["indices"] for v in actual]==original["flips"] and [a,b]==original["best_indices"][:2]
    assert abs(mean_best-oracle-original["best_shared_regret_N"])<1e-9
    return dict(target_N=goal,actions=ids.tolist(),comparisons=len(ids)*(len(ids)-1)//2,
        best_change=a!=b,best_stable_across_levels=stable,best_pair_by_level=best.tolist(),
        winner_gaps_N=np.stack([x,z],axis=1).tolist(),winner_smallest_margin_N=margin,
        robust_winner_change=bool(stable and margin>1.),best_shared=int(ids[np.argmin(shortest)]),
        best_shared_rmse_N=mean_best,separate_oracle_rmse_N=oracle,regret_N=mean_best-oracle,flips=actual)


def main():
    assert __debug__ and os.getenv("W61_SLOTS") and os.getenv("CODEX_HOOK")=="0"
    ticket=read(BASE/"MCP-RL-w61-joint/work/w61/pool/jobs/P03-dev-B03.json")
    assert ticket["state"]=="ended" and ticket["exit_code"]==0 and Path(ticket["runtime"])==P.parents[2]
    assert sha(P/"summary.json")==SHA
    s=read(P/"summary.json")
    assert s["ok"] and s["source"]=="7f4f168049d4a1720fe248264cba5796ad91bf88"
    assert sha(P/"roster.json")==s["roster_sha256"] and sha(RR)==s["source_sha256"]
    assert s["models"]["cap_slow"]==[3e6,6e4,1.2e6,1e-6,.5e-6,2.,16.]
    OUT.mkdir(exist_ok=False,parents=True)
    proof=dict(id=ID,started=time.time(),source=head(),parent=s["source"],parent_sha256=SHA,
        slots=os.environ["W61_SLOTS"],new_physics=0,real_shear_trials=0,**FLAGS)
    put(OUT/"status.json",dict(proof,state="reading"))
    found,details=identify(read(P/"roster.json"))
    put(OUT/"pulses.json",list(details.values()))
    report=s["results"]["cap_slow"]
    assert sha(P/"cap_slow.json")==report["rows_sha256"] and sha(P/"cap_slow.npz")==report["file_sha256"]
    rows=read(P/"cap_slow.json")
    assert len(rows)==len({(x["trace"],x["age_s"],x["preparation"]) for x in rows})==180
    with np.load(P/"cap_slow.npz",allow_pickle=False) as data:
        Y,B,S,F=(data[k] for k in ("values","bins","states","load"))
    assert Y.shape==(6,180,4,24,16) and B.shape==(180,4,24,200)
    assert np.allclose(B.sum(-1)*.0008,Y[-1,...,0],atol=1.e-10,rtol=1.e-9)
    assert np.allclose(B.max(-1),Y[-1,...,3],atol=1.e-10,rtol=1.e-9)
    balance=float(abs(Y[...,6]-Y[...,7:11].sum(-1)).max())
    assert balance<1.e-9 and np.min(Y[...,8:11])>=-1.e-9
    audit=[]
    for i,r in enumerate(rows):
        entry=load_check(r,S[i],found[r["trace"]])
        entry["orders"]=[ranking(Y[:,i],B[i],r,target) for target in (60,100)]
        entry["depth_delta_mm"]=(1000.*(F[-1,i,1,:,0]-F[-1,i,0,:,0])).tolist()
        signals={}
        for idx,key in [(12,"plate6"),(22,"sphere8"),(23,"relative_sphere4")]:
            v=Y[:,i,:2,idx]
            available=bool(np.all(v[...,0]>1e-4) and np.all(v[...,1]<=110)
                           and np.all(v[...,2]>=.04-1e-12) and np.all(v[...,4]<.35))
            ratio=v[:,1,0]/np.maximum(v[:,0,0],1.e-4)-1.
            large=bool(available and (np.all(ratio>=.05) or np.all(ratio<=-.05)))
            assert (available,large)==(r["probes"][key]["available"],r["probes"][key]["above_5pct"])
            signals[key]=dict(available=available,large=large,ratio=ratio.tolist(),
                 absolute_Ns=float(v[-1,1,0]-v[-1,0,0]),max_peak_N=float(v[...,1].max()))
        entry["signals"]=signals
        audit.append(entry)
    put(OUT/"audit.json",audit)
    by=[];all_orders=[q for r in audit for q in r["orders"]]
    for age,method in itertools.product(AGES,ALT):
        subset=[r for r in audit if r["age_s"]==age and r["preparation"]==method]
        assert len(subset)==15
        orders=[x for r in subset for x in r["orders"]]
        by.append(dict(age_s=age,preparation=method,n=len(subset),
            amplitude=limits([x["amplitude"] for x in subset]),
            impulse_ratio=limits([x["impulse_ratio"] for x in subset]),
            available={p:sum(r["signals"][p]["available"] for r in subset) for p in signals},
            above_5pct={p:sum(r["signals"][p]["large"] for r in subset) for p in signals},
            ratio={p:limits([x["signals"][p]["ratio"][-1] for x in subset if x["signals"][p]["available"]])
                   for p in signals},
            depth_100N_delta_mm=limits([x["depth_delta_mm"][1] for x in subset]),
            changed=sum(q["best_change"] for q in orders),
            stable_changes=sum(q["best_stable_across_levels"] for q in orders),
            robust_winners=sum(q["robust_winner_change"] for q in orders),
            any_flips=sum(len(q["flips"]) for q in orders),max_regret_N=max(q["regret_N"] for q in orders)))
    put(OUT/"conditions.json",by)
    flips=[dict(trace=r["trace"],age_s=r["age_s"],prep=r["preparation"],**q)
           for r in audit for q in r["orders"] if q["flips"]]
    result=dict(proof,ok=True,passed=False,state="done",finished=time.time(),
        raw_records=len(read(P/"roster.json")),unique_force_records=len(found),cases=len(audit),
        peak_range_N=limits([x["peak_N"] for x in details.values()]),
        native_duration_s=limits([x["positive_s"] for x in details.values()]),
        native_longest_1N_span_s=limits([x["native_longest_1N_span_s"] for x in details.values()]),
        extended_duration_s=limits([r["duration_s"] for r in audit if r["preparation"]==ALT[0]]),
        repeated_duration_s=limits([r["duration_s"] for r in audit if r["preparation"]==ALT[1]]),
        worst_state_error=max(x["strain_error"] for x in audit),max_energy_identity_error_J=balance,
        target_cases=len(all_orders),pair_comparisons=sum(q["comparisons"] for q in all_orders),
        best_changes=sum(q["best_change"] for q in all_orders),
        stable_changes=sum(q["best_stable_across_levels"] for q in all_orders),
        robust_winner_changes=sum(q["robust_winner_change"] for q in all_orders),
        raw_flips=flips,all_flips_off_optimum=bool(flips and all(x["both_nonwinners"] for q in flips for x in q["flips"])),
        maximum_gain_N=max(q["regret_N"] for q in all_orders),
        file_sha256={k:sha(OUT/k) for k in ("audit.json","pulses.json","conditions.json")},
        arrays="Ranges are min, median and max. All differences alternate minus source.",
        scope="Synthetic cap and two retardation branches. Static surface matching leaves free recovery rate unconstrained."
              " No robot pose, pressure-area or prolonged contact feasibility verified."
              " Rankings use saved native costs. Finest 0.8ms bins independently re-scored for reversal pairs."
              " Other raw bin curves unavailable, original numerical gate retained.")
    put(OUT/"summary.json",result)
    put(OUT/"status.json",dict(state="done",valid=len(audit),summary_sha256=sha(OUT/"summary.json")))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
