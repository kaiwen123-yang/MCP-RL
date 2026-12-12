"""P03-dev-B02. TM02 single-patch action ordering under physical load histories.

These are numerical identifiability checks, not admissible robot action trials.
Run under the original W61 lease with PYTHONPATH=src:scripts.
"""
import hashlib
import json
import os
import subprocess
import time
import traceback
import numpy as np
from tm02.s1_material import ReferenceColumns
from .ab import ROOT, put, sha
from .ab_b import N_PER_MPA, THICKNESS, DELAYS, HEIGHT_ATOL_M

ID = "P03-dev-B02"
TARGET = (60.,100.)
HISTORIES = ("single_220", "single_300", "single_440", "early_300", "late_300",
             "double_60gap", "double_200gap", "triple")
ACTIONS = [(z,s) for z in range(40,141,10) for s in (-.35,0.,.35)]
VARIANTS = ("virgin","anchor","alternate","alt_minus_0.1N","alt_plus_0.1N","anchor_duplicate")
MATCH_AXIS = np.arange(15.,106.)
RANK_MARGIN_N = 1.
MAX_N = 110.


def pulse(t,dur,s=0.):
    phase = np.clip(1.+t/dur,0.,1.)
    return np.sin(np.pi*(phase+s*phase*(1.-phase)))**2 if -dur<t<0. else 0.


def histories(t):
    # Nonnegative compressive loads ending at the common t=0. Gaps are free.
    p = pulse(t,.14)
    return np.array([pulse(t,.22), pulse(t,.30), pulse(t,.44), pulse(t,.30,.6),
                     pulse(t,.30,-.6), p+pulse(t+.20,.14), p+pulse(t+.34,.14),
                     p+pulse(t+.20,.14)+pulse(t+.40,.14),pulse(t,.16)])


def exposure(params,dt,progress=lambda *x:None):
    law = ReferenceColumns(params)
    peak_err,peak_e = 0.,0.
    def advance(e,q,n,h,displace=False):
        nonlocal peak_err,peak_e
        x,y,s,err = law.step(e,q,n,h,np.full(len(e),displace,bool))
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(s).all():
            raise ArithmeticError("non-finite constitutive response")
        peak_err = max(peak_err,float(err.max()))
        peak_e = max(peak_e,float(np.max(np.abs(x))))
        return x,y,s

    def prep(amps,idx):
        e = np.zeros((len(idx),2)); q = e.copy()
        for i in range(round(.54/dt)):
            load = histories((i+.5)*dt-.54)[idx]*amps
            e,q,_ = advance(e,q,-load/N_PER_MPA,dt)
        free_h = dt*10
        zero = np.zeros(len(idx))
        tick,states = 0,[]
        for age in DELAYS:
            while tick<round(age/free_h):
                e,q,_ = advance(e,q,zero,free_h)
                tick += 1
            states.append(np.column_stack([e,q]))
        return np.stack(states)

    progress("free_height_grid")
    m,g,a = len(HISTORIES),len(MATCH_AXIS),len(DELAYS)
    x = prep(np.r_[np.tile(MATCH_AXIS,m),90.],np.r_[np.repeat(np.arange(m),g),m])
    z = -THICKNESS*x[:,:,0]
    grid = z[:,:-1].reshape(a,m,g)
    match = np.full((a,m),np.nan)
    overlap = np.zeros((a,m),dtype=bool)
    for i,j in np.ndindex(a,m):
        curve,target = grid[i,j],z[i,-1]
        overlap[i,j] = np.all(np.diff(curve)>0) and curve[0] <= target <= curve[-1]
        if overlap[i,j]:
            match[i,j] = np.interp(target,curve,MATCH_AXIS)
        else:
            # Keep the failed match visible. Long-age solver coalescence cannot
            # establish an inverse, even when a residual is below the tolerance.
            match[i,j] = 60.
    progress("pressure_reintegration")
    amps = np.stack([np.zeros_like(match),np.full_like(match,90.),match,
                     match-.1,match+.1,np.full_like(match,90.)],axis=-1)
    idx = np.broadcast_to(np.arange(m)[None,:,None],amps.shape).copy()
    idx[:,:,[1,5]] = m
    paired = prep(amps.ravel(),idx.ravel()).reshape(a,a,m,len(VARIANTS),4)
    states = paired[np.arange(a),np.arange(a)]
    progress("action_panel")
    shape = (a,m,len(VARIANTS),len(ACTIONS))
    e,q = [np.repeat(y.reshape(-1,2),len(ACTIONS),axis=0)
           for y in (states[...,:2],states[...,2:])]
    depth,skew = np.array(ACTIONS,float).T
    cost = np.zeros(shape+(2,))
    impulse = np.zeros(shape)
    peak = np.zeros(shape)
    continuous = np.zeros(shape,int)
    best = np.zeros(shape,int)
    n = round(.16/dt)
    zero = np.zeros(len(e))
    for tick in range(n):
        phase = (tick+.5)/n
        trajectory = -depth*1e-6*np.sin(np.pi*(phase+skew*phase*(1.-phase)))**2/THICKNESS
        command = np.tile(trajectory,len(e)//len(trajectory))
        ef,qf,_ = advance(e,q,zero,dt)
        ec,qc,sc = advance(e,q,command,dt,True)
        select = (command<=ef[:,0]) & (sc[:,0]<0.)
        ef[select],qf[select] = ec[select],qc[select]
        e,q = ef,qf
        f = np.where(select,-sc[:,0]*N_PER_MPA,0.).reshape(shape)
        goal = np.array(TARGET)*np.sin(np.pi*phase)**2
        cost += (f[...,None]-goal)**2
        impulse += f*dt
        peak = np.maximum(peak,f)
        continuous = (continuous+1)*(f>=1.)
        best = np.maximum(best,continuous)
    if peak_e>.02 or peak_err>1e-8:
        raise ArithmeticError("strain or Newton residual outside reference limits")
    return dict(cost_N=np.sqrt(cost/n),peak_N=peak,impulse_Ns=impulse,
        support_span_s=np.maximum(0,best-1)*dt,active_40ms=best>=round(.04/dt)+1,
        free_height_m=states[...,0]*THICKNESS,q=states[...,2:],
        grid_overlap=overlap,free_grid_minmax_m=grid[:,:,[0,-1]],prep_amplitudes_N=amps,
        max_error_MPa=np.asarray(peak_err),max_strain=np.asarray(peak_e),dt_s=np.asarray(dt))


def score(batches):
    rows = []
    for i,j in np.ndindex(len(DELAYS),len(HISTORIES)):
        z = np.stack([x["free_height_m"][i,j] for x in batches])
        q = np.stack([x["q"][i,j] for x in batches])
        cost = np.stack([x["cost_N"][i,j] for x in batches])
        feasible = np.stack([x["active_40ms"][i,j] & (x["peak_N"][i,j]<=MAX_N) for x in batches])
        impulse = np.stack([x["impulse_Ns"][i,j] for x in batches])
        # Bracket the anchor by two physically distinct pressures of the
        # alternate history. Their cost range estimates sensitivity to any
        # remaining mismatch. Never edit a surface or an internal variable.
        error = abs(z[:,2]-z[:,1])
        matched = bool(all(x["grid_overlap"][i,j] for x in batches)
                       and np.all(error<=HEIGHT_ATOL_M))
        bracket = bool(matched and np.all((z[:,3]>z[:,1]) & (z[:,1]>z[:,4])))
        denom = z[:,4]-z[:,3]
        ratio = np.divide(z[:,1]-z[:,3],denom,out=np.zeros_like(denom),where=denom!=0)
        local_cost = cost[:,3]+ratio[:,None,None]*(cost[:,4]-cost[:,3])
        delta = cost[:,2]-cost[:,1]
        residual = local_cost-cost[:,1]
        common = feasible[:,1:5].all(axis=(0,1))
        eligible = np.flatnonzero(common)
        # Relative impulse at the central symmetric 80 um probe only.
        probe = ACTIONS.index((80,0.))
        J = impulse[:,:,probe]
        effect = J[:,2]-J[:,1]
        corrected = J[:,3]+ratio*(J[:,4]-J[:,3])-J[:,1]
        valid = bool(bracket and np.min(J[:,1])>1.e-4)
        entry = dict(age_s=DELAYS[i],prep=HISTORIES[j],overlap_and_match=matched,bracket=bracket,
            match_error_m=error.tolist(),free_height_m=z.tolist(),
            q_gap=np.linalg.norm(q[:,1]-q[:,2],axis=1).tolist(),
            max_duplicate_error_N=float(np.max(abs(cost[:,1]-cost[:,5]))),
            impulse_relative=(effect/J[:,1]).tolist() if valid else None,
            interpolated_relative=(corrected/J[:,1]).tolist() if valid else None,
            matched_effect_both_5pct=bool(valid and np.all(abs(corrected/J[:,1])>=.05)
                and corrected[0]*corrected[1]>0),
            common_actions=eligible.tolist(),comparisons=[])
        for t,target in enumerate(TARGET):
            if len(eligible)<2 or not bracket:
                continue
            keep = cost[:,:,:,t][:,:,eligible]
            # Require a sign flip exceeding the margin in both integrations
            # and in the complete amplitude bracket. Count each unordered pair once.
            gap = keep[:,:,:,None]-keep[:,:,None,:]
            d0 = gap[:,1]
            d1 = gap[:,2:5]
            ab = (np.max(d0,axis=0)<-RANK_MARGIN_N)&(np.min(d1,axis=(0,1))>RANK_MARGIN_N)
            ba = (np.min(d0,axis=0)>RANK_MARGIN_N)&(np.max(d1,axis=(0,1))<-RANK_MARGIN_N)
            robust = np.argwhere(np.triu(ab|ba,k=1))
            # Anchor-only and virgin-only choose among this shared diagnostic set.
            ks = np.argmin(keep[-1,:3],axis=-1)
            fixed,anchor,alternate = map(int,ks)
            values = keep[-1,2]
            common_delta = delta[:,:,t][:,eligible]
            nuisance = residual[:,:,t][:,eligible]
            entry["comparisons"].append(dict(target_N=target,pairs=len(eligible)*(len(eligible)-1)//2,
                max_raw_delta_N=float(abs(common_delta).max()),
                max_interpolated_delta_N=float(abs(nuisance).max()),
                max_estimated_height_term_N=float(abs(common_delta-nuisance).max()),
                fine_best_indices_virgin_anchor_alternate=eligible[ks].tolist(),
                fine_anchor_transfer_regret_N=float(values[anchor]-values[alternate]),
                fine_virgin_transfer_regret_N=float(values[fixed]-values[alternate]),
                flips=eligible[robust].tolist()))
        rows.append(entry)
    comps = [c for row in rows for c in row["comparisons"]]
    return dict(conditions=len(rows), matched=sum(row["overlap_and_match"] for row in rows),
        bracketed=sum(row["bracket"] for row in rows), eligible_targets=len(comps),
        robust_pairs=sum(c["pairs"] for c in comps), robust_flips=sum(len(c["flips"]) for c in comps),
        impulse_at_least_5pct=sum(row["matched_effect_both_5pct"] for row in rows),
        max_interpolated_delta_N=max((c["max_interpolated_delta_N"] for c in comps),default=None),
        max_anchor_transfer_regret_N=max((c["fine_anchor_transfer_regret_N"] for c in comps),default=None),
        max_virgin_transfer_regret_N=max((c["fine_virgin_transfer_regret_N"] for c in comps),default=None),
        rows=rows)


def main():
    if os.getenv("CODEX_HOOK")!="0" or not os.getenv("W61_SLOTS"):
        raise RuntimeError("requires W61 lease")
    dest = ROOT/"work"/"p03"/ID
    dest.mkdir(parents=True,exist_ok=False)
    path = ROOT/"experiments/terrain_memory/w63/materials.json"
    protocol = dict(id=ID,slots=os.environ["W61_SLOTS"],pid=os.getpid(),issued_unix=time.time(),
        source=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        materials_sha256=sha(path),history_axis=HISTORIES,variant_axis=VARIANTS,ages_s=DELAYS,
        actions_um_skew=ACTIONS,force_targets_N=TARGET,match_tolerance_m=HEIGHT_ATOL_M,
        clock="Original free stress after complete preload. 1ms/0.5ms strokes, 10ms/5ms free.",
        pulse="90N 160ms anchor. Match pre-query free height by 15..105N amplitude only.",
        sensitivity="alternate amplitude +/-0.1N must bracket anchor. Linear interpolation is a diagnostic estimate.",
        score="160ms time RMS force tracking error to 60N or 100N sin^2. Lower wins.",
        admissibility="Both clocks, both histories and pressure bracket. Peak <=110N and >=1N for 40ms.",
        ranking="Pairwise reversal with >1N cost margins at both clocks and all bracket loads.",
        scope="Offline normal TM02 coupons only. No robot, calibration, rollout or deployable sensor claims.",
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,
        M1=False,M2=False,G1=False,G2=False,formal_training_allowed=False)
    put(dest/"issued.json",protocol)
    results,issues={},{}
    for row in json.loads(path.read_bytes())["splits"]["development"]:
        k = str(row["id"])
        if k not in ("630801","630802","630803"):
            continue
        try:
            params = row["parameters"]
            if hashlib.sha256(json.dumps(params,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=row["sha256"]:
                raise ValueError("material identity")
            batch,files=[],{}
            for dt in (.001,.0005):
                def progress(stage):
                    put(dest/"status.json",dict(state="running",stage=stage,material=k,
                        dt_s=dt,valid=len(results),issues=issues,unix=time.time()))
                raw = exposure(params,dt,progress)
                f = dest/f"{k}-{round(dt*1e6)}us.npz"
                with f.open("xb") as fp:
                    np.savez_compressed(fp,**raw)
                with np.load(f,allow_pickle=False) as check:
                    if any(not np.array_equal(check[name],value) for name,value in raw.items()):
                        raise ValueError("panel readback")
                files[f.name]=sha(f)
                batch.append(raw)
            summary=score(batch)
            put(dest/(k+".json"),summary)
            files[k+".json"]=sha(dest/(k+".json"))
            results[k]=dict(files=files,**{key:v for key,v in summary.items() if key!="rows"})
        except Exception:
            issues[k]=traceback.format_exc()
    final=dict(protocol,ok=len(results)==3,valid=len(results),results=results,issues=issues,
        state="done" if len(results)==3 else "issue",passed=False,finished_unix=time.time())
    put(dest/"summary.json",final)
    put(dest/"status.json",dict(state=final["state"],issues=issues,valid=len(results),sha256=sha(dest/"summary.json")))
    print(json.dumps(final),flush=True)
    if issues or len(results)!=3:
        raise SystemExit(2)


if __name__=="__main__":
    main()
