"""B08 independent B05–07 validation from terminal records. No new physics or training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from p02x.resident import FLAGS,head,put,read

ID="P03-dev-B08"
BASE=Path("/root/autodl-tmp")
OUT=Path.cwd()/"work/p03"/ID
POOL=BASE/"MCP-RL-w61-joint/work/w61/pool/jobs"
S5=BASE/"MCP-RL-p03-4af6071a63aa/work/p03/P03-dev-B05"
S6=BASE/"MCP-RL-p03-ce85451ff4dc/work/p03/P03-dev-B06"
D5="582363dab64a16f1f3da94ccda8b51bbf4f696c736b98bc399778a25f1cc625f"
D6="53ec14d0f2a0e986d288fd3c8fd9af4aed3ab822d1dffd4cd0d5125b13170893"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_npz(p,expected):
    assert sha(p)==expected
    with np.load(p,allow_pickle=False) as d:
        return {k:d[k] for k in d.files}


def profile(name,source,panel,cohort):
    pre=read_npz(S5/(name+".npz"),source["models_completed"][name]["sha256"])
    result=panel["results"][name]
    # Only the small scoring arrays are needed from the sealed physics file.
    path=S6/(name+".npz")
    assert sha(path)==result["scores_sha256"]
    with np.load(path,allow_pickle=False) as q:
        y=q["scores"][-1,:,:,:,:21]
        active=q["admissible"][...,:21]
    p=pre["force_N"]
    mass=np.sum(p,2)*.0002
    selected=pre["admitted"]
    assert np.all(pre["prepared"][:,1:][selected])
    assert np.max(abs(mass[:,1:]-mass[:,:1])[selected])<=1.e-8
    delta=(pre["state"][:,1:]-pre["state"][:,:1])[selected]
    t,u=source["models"][name][5:7]
    # Identical instantaneous and delayed compression sum plus identical
    # Kelvin moments imply the full zero-stress height and velocity histories.
    free_bound=np.max(abs(delta[:,0]+delta[:,1])+abs(delta[:,2])+abs(delta[:,3]))*.05
    rate_bound=np.max(abs(delta[:,2])/t+abs(delta[:,3])/u)*.05
    assert free_bound<=1e-9 and rate_bound<=1e-8
    same=active[:,:,:1]&active[:,:,1:]&selected[None,:,:,None]
    diff=(y[:,:,1:]-y[:,:,:1])[same]
    denom=np.broadcast_to(y[:,:,:1,:,0],same.shape)[same]
    goals=flips=changes=0
    for a,i,j in np.argwhere(same.sum(-1)>=2):
        for g in (4,5):
            score=y[a,i,[0,j+1],:,g][:,same[a,i,j]]
            best=score.argmin(1)
            goals+=1
            changes+=int(best[0]!=best[1])
            flips+=int(((score[0,:,None]-score[0,None,:]>1.)&
                        (score[1,None,:]-score[1,:,None]>1.)).sum())
    idx=np.flatnonzero(cohort["law"]==name)
    age,i,v=[cohort[k][idx] for k in ("clock","trace","variant")]
    assert np.array_equal(cohort["truth"][idx],np.take(y[age,i,v],[0,1,4,5],axis=-1))
    assert np.array_equal(cohort["admissible"][idx],active[age,i,v])
    # Confirm the stored pressure prefix and free-surface emissions were
    # computed entirely from the pre-query history, never from a query label.
    for idx0,aa,ii,vv in zip(idx,age,i,v):
        length=pre["lengths"][ii]
        f=p[ii,vv,:length]
        aligned=np.r_[np.zeros((-len(f))%10),f].reshape(-1,10).mean(-1)
        noise=np.random.default_rng(707001+ii).normal(0.,1.,len(aligned))
        measured=np.maximum(0.,np.rint((aligned+noise)*2.)/2.)
        binned=np.r_[len(measured)/500.,[v0.mean() for v0 in np.array_split(measured,64)]]
        assert np.allclose(cohort["pressure"][idx0],binned,atol=1e-10,rtol=0)
        age0=source["ages_s"][aa]
        tau=age0-(.002+.01*np.arange(17))
        assert tau.min()>0.
        c,h,q,r=pre["state"][ii,vv]
        z=.05*(c+h+q*np.exp(-tau/t)+r*np.exp(-tau/u))
        surface=np.round(1e6*(z+np.random.default_rng(710011+ii).normal(0.,5e-6,17)))/1000.
        assert np.array_equal(np.diff(surface),cohort["free"][idx0])
        assert np.allclose(cohort["geometry"][idx0],[np.log(age0),surface[0]])
        recent=np.r_[np.zeros(320),measured,np.zeros(round((age0-.002)*500))][-320:]
        assert np.allclose(cohort["recent"][idx0],np.r_[.64,recent.reshape(64,5).mean(1)])
    return dict(verified_rows=len(idx),free_height_bound_m=float(free_bound),
        free_velocity_bound_m_s=float(rate_bound),split_max_um=float(np.max(abs(delta[:,0]))*50000.),
        goals=goals,changed_winners=changes,finest_flips=flips,valid_actions=int(same.sum()),
        largest_abs_impulse_fraction=float(np.max(abs(diff[:,0]/denom))) if len(diff) else None,
        largest_abs_score_difference_N=float(np.max(abs(diff[:,4:6]))) if len(diff) else None,
        reuse=result.get("reuse"))


def score(y,pred,mask):
    assert len(y)%5==0 and np.isfinite(pred).all()
    yh=y.reshape(-1,5,21,4)
    p=pred.reshape(yh.shape)
    m=mask.reshape(yh.shape[:-1])
    eligible=m[:,1:]&m[:,:1]
    err=(p-yh)
    shift=err[:,1:]-err[:,:1]
    null=yh[:,1:]-yh[:,:1]
    chosen=p[...,2:4].argmin(axis=2)
    rejected=int((~np.take_along_axis(m,chosen,axis=2)).sum())
    pair_regret=[]
    for i,j in np.argwhere(eligible.sum(-1)>=2):
        truth=yh[i][[0,j+1]][:,eligible[i,j],2:]
        forecasts=p[i][[0,j+1]][:,eligible[i,j],2:]
        pick=forecasts.argmin(axis=1)
        loss=np.take_along_axis(truth,pick[:,None,:],axis=1)[:,0,:]-truth.min(1)
        pair_regret.extend(loss.mean(0))
    available=int(eligible.sum())
    return dict(n=len(y),mae=abs(err).mean((0,1,2)).tolist(),
        pair_delta_mae=abs(shift).mean((0,1,2)).tolist(),zero_delta_mae=abs(null).mean((0,1,2)).tolist(),
        eligible_pairs=available,conditional_regret_N=float(np.mean(pair_regret)) if pair_regret else None,
        eligible_delta_mae=abs(shift[eligible]).mean(0).tolist() if available else None,
        eligible_zero_delta_mae=abs(null[eligible]).mean(0).tolist() if available else None,
        unrestricted_failed=rejected,failure_rate=rejected/chosen.size)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--source",required=True)
    args=cli.parse_args()
    assert __debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("W61_SLOTS")
    ticket=read(POOL/"P03-dev-B07.json")
    t=Path(ticket["runtime"])
    assert ticket["state"]=="ended" and ticket["exit_code"]==0
    assert len(args.source) in (12,40) and t==BASE/("MCP-RL-p03-"+args.source[:12])
    root=t/"work/p03/P03-dev-B07"
    prior,control,src=[read(p/"summary.json") for p in (S5,S6,root)]
    assert sha(S5/"summary.json")==D5==src["preparation"]
    assert sha(S6/"summary.json")==D6==src["observations"]
    assert sha(root/"summary.json")==read(root/"status.json")["summary_sha256"]
    assert src["source"].startswith(args.source) and src["valid"]==18*len(src["outcomes"])
    OUT.mkdir(exist_ok=False,parents=True)
    started=dict(id=ID,source=head(),parent=src["source"],started=time.time(),new_physics=0,
        new_fits=0,formal_training_allowed=False,**FLAGS)
    put(OUT/"status.json",dict(started,state="prefix"))
    co=read_npz(root/"cohort.npz",src["cohort_sha256"])
    diagnostics={name:profile(name,prior,control,co) for name in sorted(set(co["law"]))}
    put(OUT/"materials.json",diagnostics)
    rows=[]
    for stem,expected in src["outcomes"].items():
        put(OUT/"status.json",dict(started,state="evaluation",fold=stem,valid=len(rows)))
        assert sha(root/(stem+".json"))==expected
        item=read(root/(stem+".json"))
        assert sha(root/(stem+".pt"))==item["checkpoint"]["sha256"]
        z=read_npz(root/(stem+".npz"),item["prediction_sha256"])
        I,J=z["train"],z["test"]
        assert all(not set(co[k][I])&set(co[k][J]) for k in ("trace","parent","law"))
        assert "dual_transfer" not in co["law"][I]
        assert set(co["parent"][J])=={item["held_parent"]} and set(co["law"][J])=={item["held_law"]}
        assert np.all(np.isin(z["shuffle"][np.r_[I,J]],I))
        for group in (I,J):
            peer=z["neighbor"][group]
            assert np.all(np.isin(peer,group)) and np.all(co["variant"][group]!=co["variant"][peer])
            assert all(np.array_equal(co[k][group],co[k][peer]) for k in ("trace","parent","law","clock"))
            assert np.all(co["parent"][z["shuffle"][group]]!=co["parent"][group])
        for l,ref in enumerate(item["metrics"]):
            pred=co["physics"][J] if ref["seed"] is None else z["predictions"][l]
            m=score(co["truth"][J],pred,co["admissible"][J])
            for k in ("mae","pair_delta_mae","zero_delta_mae","conditional_regret_N","unrestricted_failed"):
                assert (m[k] is None and ref[k] is None) or np.allclose(m[k],ref[k],rtol=1e-8,atol=1e-10),k
            rows.append(dict(fold=stem,parent=item["held_parent"],held_law=item["held_law"],
                             arm=ref["arm"],seed=ref["seed"],**m))
    put(OUT/"rows.json",rows)
    macro={}
    for soil in ["all",*sorted(set(r["held_law"] for r in rows))]:
        macro[soil]={}
        for arm in [*src["arms"],"calibrated_model"]:
            r=[v for v in rows if v["arm"]==arm and soil in ("all",v["held_law"])]
            by=[]
            for h in sorted(set(v["parent"] for v in r)):
                hh=[x for x in r if x["parent"]==h]
                by.append({k:np.mean([d[k] for d in hh],axis=0).tolist() for k in (
                    "mae","pair_delta_mae","eligible_delta_mae","eligible_zero_delta_mae",
                    "conditional_regret_N","failure_rate") if all(d[k] is not None for d in hh)})
            if by:
                macro[soil][arm]={k:np.mean([a[k] for a in by],axis=0).tolist() for k in by[0]
                                  if all(k in a for a in by)}
    result=dict(started,state="done",ok=True,passed=False,finished=time.time(),models=src["valid"],
        valid=len(rows),folds=len(src["outcomes"]),parents=len(set(co["parent"])),macro=macro,
        rows_sha256=sha(OUT/"rows.json"),diagnostics_sha256=sha(OUT/"materials.json"),
        scope="Equal parent summaries. Synthetic measurements and fitted constitutive prior only."
              " No deployment, new independent soil, or proof of decision utility.")
    put(OUT/"summary.json",result)
    put(OUT/"status.json",dict(state="done",valid=len(rows),summary_sha256=sha(OUT/"summary.json")))
    print(json.dumps(dict(verified=len(rows),folds=result["folds"])),flush=True)


if __name__=="__main__":
    main()
