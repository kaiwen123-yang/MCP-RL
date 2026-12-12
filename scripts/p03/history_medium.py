"""P03-dev-B03. Offline passive-column and directional-friction experiments.

All parameter sets are hypotheses. No calibration, no closed-loop training.
Run from the frozen runtime using scripts/p03/launch.sh under a W61 lease.
"""
import hashlib
import itertools
import json
import math
import os
import time
import traceback
from pathlib import Path
import numpy as np
from p02x.resident import FLAGS, head, put
from .history_medium_law import (AREA, HEIGHT, RADIUS, NATIVE, pressure_history,
    energy, sample, force_queries, shear)

ID="P03-dev-B03"
OUT=Path.cwd()/"work/p03"/ID
RR=Path("/root/autodl-tmp/MCP-RL-p02x-a6abc1fd87f6/work/p02x/rr5k.npz")
DIGEST="fe92541f79485652e11b9b9cebb7aa572815dca5f3c7dfc8c2f58bfc9477ba36"
AGES=np.array([.4,.9,1.8,4.,8.,16.5])
VARIANTS=["source","alternative","virgin_relative_to_matched_surface","virgin_absolute"]
HISTORIES=["native_force","duration_x3","two_native_pulses_100ms_gap"]
# E, onset stress, cap hardening modulus, retardation compliances and times.
# All choices fixed before evaluating the corpus. They are not soil estimates.
LAWS={
    "cap_geometry_only": (3e6,6e4,1.2e6,0.,0.,.5,4.),
    "two_retardations": (3e6,0.,0.,1e-6,.5e-6,.5,4.),
    "cap_fast": (3e6,6e4,1.2e6,1e-6,.5e-6,.5,4.),
    "cap_slow": (3e6,6e4,1.2e6,1e-6,.5e-6,2.,16.),
}
LEVELS=[(200,16),(200,32),(100,16),(100,32),(100,64),(50,64)]
PLATES=[("plate",d,s) for d in (2.,3.,4.,5.,6.,7.,8.) for s in (-.35,0.,.35)]
PROBES=[("sphere",6.,0.),("sphere",8.,0.),("relative_sphere",4.,0.)]
ACTIONS=PLATES+PROBES
METRICS=["impulse_Ns","peak_N","span_1N_s","peak_0p8ms_N","max_strain","min_viscous_step_Pa",
    "endpoint_work_J","storage_change_J","viscous_loss_J","yield_loss_J","endpoint_bias_J",
    "balance_error_J","max_column_abs_balance_Pa","RMSE_60N_N","RMSE_100N_N","first_force_s"]
LOADED=["extra_depth_m","final_free_depth_m","min_viscous_step_Pa",*METRICS[6:12]]
SHEAR=["initial_orientation_x","initial_orientation_y","resisting_work_J","peak_resistance_N",
       "normal_impulse_Ns","largest_orientation_norm","preparation_resisting_work_J",
       "query_friction_work_J","query_total_travel_m","minimum_step_loss_J"]
ACTIVE_S=.04
MAX_PEAK=110.
IMPULSE_FLOOR=1e-4
MATCH_M=1e-9
TOL=.05
MARGIN_N=1.
SHEAR_LENGTHS=(.0025,.005,.010)
SHEAR_TIMES=(.5,4.,16.5)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(name,**arrays):
    p=OUT/(name+".npz")
    with p.open("xb") as f:
        np.savez_compressed(f,**arrays)
    with np.load(p,allow_pickle=False) as test:
        if set(test.files)!=set(arrays) or any(not np.array_equal(test[k],a) for k,a in arrays.items()):
            raise ArithmeticError("NPZ mismatch")
    return digest(p)


def sources():
    if digest(RR)!=DIGEST:
        raise ValueError("RR source mismatch")
    paths=[]; roster=[]; unique={}
    with np.load(RR,allow_pickle=False) as data:
        if len(data.files)!=22:
            raise ValueError("native denominator changed")
        for name in sorted(data.files):
            z=data[name].astype(float)
            if z.shape!=(10000,10) or not np.isfinite(z).all() or not np.array_equal(
                    np.rint(z[:,0]*5000),np.arange(35001,45001)):
                raise ValueError("5 kHz clock or channels")
            spans=np.flatnonzero(np.diff(np.r_[False,z[:,6]>0.,False])).reshape(-1,2)
            pulses=[(int(i),int(j)) for i,j in spans if i and j<len(z) and j-i>=201
                    and z[i-1,6]==0. and z[j,6]==0.]
            item=dict(record=name,parent=name.split("_")[0],complete_pulses=len(pulses))
            if pulses:
                i,j=pulses[0]
                fz=np.ascontiguousarray(z[i:j,6])
                dxy=np.diff(z[i:j+1,1:3],axis=0)
                trace=np.ascontiguousarray(np.c_[fz,dxy],dtype="<f8")
                h=hashlib.sha256(trace.tobytes()).hexdigest()
                if h not in unique:
                    unique[h]=len(paths)
                    paths.append((fz,dxy))
                item.update(trace=unique[h],trace_sha256=h,first=i,stop_exclusive=j,
                    normal_sha256=hashlib.sha256(fz.tobytes()).hexdigest(),
                    duration_s=(j-i)*NATIVE,peak_N=float(fz.max()),impulse_Ns=float(fz.sum()*NATIVE),
                    xy_travel_m=float(np.linalg.norm(dxy,axis=1).sum()),net_xy_m=dxy.sum(0).tolist(),
                    original_z_range_m=float(np.ptp(z[i:j,3])))
            else:
                item.update(trace=None,issue="no positive complete pressure pulse")
            roster.append(item)
    return paths,roster


def normal_preparations(paths,law):
    records=[]; states=[]; good=[]; budgets=[]
    k,Y,H,J,L,t1,t2=law
    for serial,(fz,_) in enumerate(paths):
        unit=[pressure_history(fz,h,1.,law) for h in range(3)]
        peak=fz.max()/AREA
        for age in AGES:
            decay=np.array([1.,np.exp(-age/t1),np.exp(-age/t2)])
            anchor=unit[0][:3]*decay
            target=anchor.sum()
            for h in (1,2):
                # Invert the stress-controlled free height only. No probe data
                # are used. Re-integrate the scaled physical force afterwards.
                delayed=(unit[h][:3]*decay)[1:].sum()
                if H>0 and (delayed==0 or peak*target>Y*delayed):
                    scale=(target+Y/H)/(delayed+peak/H)
                elif delayed>0:
                    scale=target/delayed
                else:
                    scale=1.
                allowed=bool(0.<scale and scale*fz.max()<=MAX_PEAK)
                used=float(scale) if allowed else 1.
                other=pressure_history(fz,h,used,law)
                alt=other[:3]*decay
                gap=abs(alt.sum()-target)*HEIGHT
                matched=bool(allowed and gap<=MATCH_M and max(unit[0][3],other[3])<.35)
                initial=np.stack([anchor,alt,np.zeros(3),np.zeros(3)])
                states.append(initial)
                good.append(matched)
                budget=[]
                for raw,aged in ((unit[0],anchor),(other,alt)):
                    U=energy(0.,aged[0],aged[1],aged[2],k,H,J,L)
                    dissipated_at_rest=raw[6]-U
                    if (dissipated_at_rest < -1e-7 or raw[4]<-1e-7 or abs(raw[10])>1e-5
                            or raw[3]>=1. or not np.isfinite(raw).all()):
                        raise ArithmeticError("preparation energy balance")
                    budget.append(np.r_[raw[3],raw[4],np.array([raw[5],U,raw[7],dissipated_at_rest,
                                      raw[8],raw[9],raw[10]])*HEIGHT*AREA])
                budgets.append(budget)
                records.append(dict(trace=serial,age_s=float(age),preparation=HISTORIES[h],
                    target_amplitude=float(scale),applied_amplitude=used,within_range=allowed,
                    anchor_peak_N=float(fz.max()),alt_peak_N=float(fz.max()*used),
                    anchor_depth_m=float(HEIGHT*target),height_error_m=float(gap),
                    matched=matched,coalesced=bool(max(target,alt.sum())*HEIGHT<MATCH_M),
                    hidden_strain_gap=float(np.linalg.norm(anchor-alt))))
    return records,np.array(states),np.array(good),np.array(budgets)


def evaluate(initial,law,us,rings):
    dt=us*1.e-6
    state=initial.reshape(-1,3)
    # For the zero-history geometry control move the probe origin relative
    # to an independently virgin plate. Never copy a hidden state to it.
    surface=initial[:,0,:].sum(1)*HEIGHT
    settings=np.zeros((len(initial),4,len(ACTIONS)))
    settings[:,2,:]=surface[:,None]
    phases=np.arange(1,round(.16/dt)+1)*dt/.16
    commands=[];quadrature=[]
    for i,(tool,z,s) in enumerate(ACTIONS):
        commands.append(.001*z*np.sin(np.pi*(phases+s*phases*(1.-phases)))**2)
        quadrature.append(1 if tool=="plate" else rings)
        if tool=="relative_sphere":
            settings[:,:2,i]=-surface[:,None]
            settings[:,2,i]=0.
            settings[:,3,i]=-surface
            # The uniformly prepared disk must cover the probe even if its
            # surface fully recovers by the end of the prescribed stroke.
            if np.max(surface)+.001*z >= RADIUS-math.sqrt(RADIUS**2-AREA/math.pi):
                raise ArithmeticError("relative sphere exceeds prepared footprint")
    y,bins=sample(state,law,dt,np.array(commands),np.array(quadrature),settings.reshape(len(state),-1))
    f=force_queries(state,law,dt)
    if (not np.isfinite(y).all() or not np.isfinite(bins).all() or not np.isfinite(f).all()
            or y[:,:,4].max()>=1. or y[:,:,5].min() < -1e-7 or y[:,:,12].max()>1e-5
            or f[:,:,2].min() < -1e-7 or np.max(abs(f[:,:,-1]))>1e-9
            or np.min(bins)<0. or not np.allclose(y[:,:,0],.0008*bins.sum(2),atol=1e-10,rtol=1e-10)):
        raise ArithmeticError("energy, domain or pressure integration check")
    return tuple(x.reshape(len(initial),4,*x.shape[1:]) for x in (y,bins,f))


def relative(a,b,floor):
    return abs(a-b)/np.maximum(abs(b),floor)


def summarize(records,good,Y,B,F):
    # All numerical contrasts have the same physical query clock.
    edges=[(0,1),(0,2),(1,3),(2,3),(3,4),(4,5)]
    stable=np.ones(Y.shape[1:4],bool)
    checks=[]
    for i,j in edges:
        A,C=Y[i],Y[j]
        discrepancies=[
            relative(A[...,0],C[...,0],IMPULSE_FLOOR),
            relative(A[...,1],C[...,1],.1),
            relative(A[...,3],C[...,3],.1),
            np.linalg.norm(B[i]-B[j],axis=-1)/np.maximum(np.linalg.norm(B[j],axis=-1),.1)]
        ok=np.maximum.reduce(discrepancies)<=TOL
        stable &= ok
        checks.append(dict(left=LEVELS[i],right=LEVELS[j],outside_5pct=int((~ok).sum()),n=int(ok.size),
            max_relative=[float(v.max()) for v in discrepancies],
            force_depth_max_change_m=float(np.max(abs(F[i,...,0]-F[j,...,0])))))
    # Use both matched histories and all numerical levels to assess availability.
    available = ((Y[:,:,:2,:,1]<=MAX_PEAK)&(Y[:,:,:2,:,2]>=ACTIVE_S-1e-12)&
                 (Y[:,:,:2,:,4]<.35)&(Y[:,:,:2,:,0]>IMPULSE_FLOOR)).all(axis=(0,2))
    available &= stable[:,:2].all(axis=1)
    anchor=PLATES.index(("plate",6.,0.))
    probe_ids=[anchor,len(PLATES)+1,len(PLATES)+2]
    labels=["plate6","sphere8","relative_sphere4"]
    targets=[]
    for n,r in enumerate(records):
        probes={}
        for a,name in zip(probe_ids,labels):
            j=Y[:,n,:,a,0]
            diff=j[:,1]-j[:,0]
            reliable=bool(good[n] and available[n,a])
            geom=float(abs(r["height_error_m"])*.16*AREA*3e6/HEIGHT)
            passed=bool(reliable and (np.all(diff>0) or np.all(diff<0))
                        and np.all(abs(diff)>=TOL*j[:,0]) and geom<=TOL*min(j[:,0])/3.)
            probes[name]=dict(available=reliable,above_5pct=passed,
                impulse_Ns=j[-1].tolist(),signed_alt_minus_source_Ns=float(diff[-1]),
                relative=float(diff[-1]/j[-1,0]) if j[-1,0]>IMPULSE_FLOOR else None,
                height_mismatch_elastic_scale_Ns=geom)
        r["probes"]=probes
        r["controlled_extra_depth_m"]=F[-1,n,:,:,0].tolist()
        r["controlled_alt_minus_source_m"]=(F[-1,n,1,:,0]-F[-1,n,0,:,0]).tolist()
        r["orders"]=[]
        # Only identical plate geometry and duration compete. The spherical
        # queries remain separate metrology probes, never additional actions.
        ids=np.flatnonzero(available[n,:len(PLATES)])
        r["common_actions"]=ids.tolist()
        if not good[n] or len(ids)<2:
            continue
        for t,goal in enumerate((60,100)):
            cost=Y[:,n,:,:,13+t][:,:,ids]
            gaps=cost[:,:2,:,None]-cost[:,:2,None,:]
            u,v=gaps[:,0],gaps[:,1]
            reverse=((u>MARGIN_N)&(v<-MARGIN_N)).all(0)|((u<-MARGIN_N)&(v>MARGIN_N)).all(0)
            flips=np.argwhere(np.triu(reverse,k=1))
            ref=cost[-1]
            common=ref[:2].mean(0)
            optimal=ref[:2].min(1).mean()
            # Give the strongest geometry-only comparator the best shared
            # action chosen in hindsight for each indistinguishable pair.
            q=dict(goal_N=goal,comparisons=len(ids)*(len(ids)-1)//2,
                flips=ids[flips].tolist(),best_indices=ids[ref.argmin(1)].tolist(),
                best_shared_action=int(ids[common.argmin()]),best_shared_rmse_N=float(common.min()),
                separate_oracle_rmse_N=float(optimal),
                best_shared_regret_N=float(common.min()-optimal),
                rebased_virgin_regret_N=float(common[ref[2].argmin()]-optimal),
                bare_virgin_regret_N=float(common[ref[3].argmin()]-optimal))
            r["orders"].append(q)
            targets.append(q)
    by_age=[]
    for age in AGES:
        rows=[r for r in records if r["age_s"]==age]
        by_age.append(dict(age_s=float(age),pairs=len(rows),matched=sum(r["matched"] for r in rows),
            stable_probes={k:sum(r["probes"][k]["available"] for r in rows) for k in labels},
            above_5pct={k:sum(r["probes"][k]["above_5pct"] for r in rows) for k in labels},
            contexts_with_flip=sum(any(q["flips"] for q in r["orders"]) for r in rows),
            max_abs_depth_difference_mm=1000.*max((abs(y) for r in rows if r["matched"]
                for y in r["controlled_alt_minus_source_m"]),default=0.)))
    return dict(pairs=len(records),matched=int(good.sum()),numerical_checks=checks,
        coalesced=sum(r["coalesced"] for r in records),max_strain=float(Y[...,4].max()),
        max_energy_error_J=float(abs(Y[...,11]).max()),max_algorithmic_bias_J=float(Y[...,10].max()),
        max_summed_loss_J=float((Y[...,8]+Y[...,9]).max()),eligible_targets=len(targets),
        comparisons=sum(q["comparisons"] for q in targets),flips=sum(len(q["flips"]) for q in targets),
        targets_with_flip=sum(bool(q["flips"]) for q in targets),
        max_oracle_gain_over_best_shared_N=max((q["best_shared_regret_N"] for q in targets),default=None),
        by_age=by_age)


def direction(paths):
    panel=[]
    for length,life in itertools.product(SHEAR_LENGTHS,SHEAR_TIMES):
        panel.append([[shear(f,s,AGES,length,life,r) for r in (1,2,4)] for f,s in paths])
    raw=np.asarray(panel)
    if (not np.isfinite(raw).all() or raw[...,5].max()>1.+1e-10 or raw[...,6].min()<-1.e-10
            or raw[...,9].min()<-1e-10 or abs(raw[...,2]+raw[...,7]).max()>1.e-10
            or abs(raw[...,8]-.008).max()>1e-10 or abs(raw[...,4]-8.).max()>1e-10):
        raise ArithmeticError("fabric passivity, common travel or normal clock")
    w=raw[...,2]
    effect=.5*(w[...,0,0]+w[...,1,1]-w[...,0,1]-w[...,1,0])
    den=w[...,:2,:].mean(axis=(-2,-1))
    cdir=effect/np.maximum(den,1e-8)
    mirror=max(float(abs(w[...,0,0]-w[...,1,1]).max()),float(abs(w[...,0,1]-w[...,1,0]).max()))
    no_pre=float(abs(w[...,2,0]-w[...,2,1]).max())
    no_direction=float(abs(effect[...,1]).max())
    if max(mirror,no_pre,no_direction)>1e-10:
        raise ArithmeticError("fabric symmetry or no-direction check")
    # A directional comparison holds normal pressure and total belt travel
    # equal. A reversal here describes drag, not vertical-support superiority.
    gap=w[...,0]-w[...,1]
    rev=((gap[...,0]>.005)&(gap[...,1]<-.005))|((gap[...,0]<-.005)&(gap[...,1]>.005))
    robust=rev.all(axis=2)&(np.abs(cdir).min(axis=2)>=TOL)
    stable=(np.ptp(w,axis=2)<=TOL*np.maximum(w[:,:,2],1.e-8)).all(axis=(-1,-2))
    viable=(den.min(axis=2)>1e-8)&stable
    rows=[]
    for k,(length,life) in enumerate(itertools.product(SHEAR_LENGTHS,SHEAR_TIMES)):
        for j,beta in enumerate((-.25,0.,.25)):
            by=[]
            for i,age in enumerate(AGES):
                val=effect[k,:,2,i,j]
                by.append(dict(age_s=float(age),signed_Cdir_median_J=float(np.median(val)),
                    signed_Cdir_range_J=[float(val.min()),float(val.max())],
                    eligible=int(viable[k,:,i,j].sum()),
                    flips=int((robust[k,:,i,j]&viable[k,:,i,j]).sum())))
            rows.append(dict(length_m=length,decay_s=life,coupling=beta,by_age=by))
    return dict(rows=rows,raw_shape=list(raw.shape),max_abs_mirror_error_J=mirror,
        max_abs_no_pre_error_J=no_pre,max_abs_isotropic_interaction_J=no_direction,
        max_work_error_J=float(abs(raw[...,2]+raw[...,7]).max()),
        max_level_change_J=float(np.ptp(w,axis=2).max()),normal_impulse_Ns=8.,
        real_shear_trials=0,physical_transfer_established=False,
        file=save("direction",raw=raw,Cdir_J=effect,relative=cdir,eligible=viable,robust_flip=robust&viable))


def protocol():
    return dict(id=ID,source=head(),issued_unix=time.time(),pid=os.getpid(),slots=os.environ["W61_SLOTS"],
        **FLAGS,source_packet=str(RR),source_sha256=DIGEST,
        selection="All 22 P01 branches. First positive RR run of >=201 rows between two exact zeros."
                  " Identical Fz and XY increments use one trace. No independence claim.",
        pressure="Observed Fz/0.001 on an ideal fixed disk. The recorded z is reported only."
                 " Alternative preparation uses the same samples held 3 times as long, or two pulses."
                 " Amplitude solved from free height at age, then re-integrated. Common zero-load start at last release.",
        alternative_infeasible="Count in denominator. If target exceeds 110N or is not positive,"
                               " measure unscaled alternative for diagnostic use only.",
        models=LAWS,parameters=["spring_Pa","yield_Pa","hardening_Pa","J1_Pa_inv","J2_Pa_inv",
                              "tau1_s","tau2_s"],
        equation="e=p/E+c+q1+q2, tau_i*dq_i/dt=J_i*p-q_i."
                 " H>0 activates dc>=0, p<=Y+H*c, dc*(p-Y-H*c)=0."
                 " Free e=c+q1+q2 at p=0. Exact Kelvin hold, unilateral contact.",
        layer_depth_m=HEIGHT,prepared_area_m2=AREA,sphere_radius_m=RADIUS,ages_s=AGES.tolist(),
        energy="Endpoint work = change in spring, hardening and Kelvin energy + yield and viscous loss"
               " + endpoint quadrature bias. Compressive stress and strain are positive."
               " Fixed-area no-flux columns, density ratio 1/(1-e). No lateral transport or independent mass validation.",
        metrics=METRICS,force_query_metrics=LOADED,preparation_metrics=["max_strain","min_viscous_step_Pa",
              "endpoint_work_J","storage_at_query_J","loaded_viscous_loss_J","free_viscous_loss_J",
              "yield_loss_J","endpoint_bias_J","balance_error_J"],
        actions=ACTIONS,history_axis=VARIANTS,levels_us_annuli=LEVELS,
        query="160 ms. Depth z*sin(pi*(s+skew*s*(1-s)))^2, s=t/160ms."
              " Sphere integrates equal-area radial rings, plate uniform. Separate uniform force probes"
              " at 60/100N times sin^2(pi*s) measure additional depth, never commanded-force reward.",
        registration="1 nm surface match over entire disk. Same-age no-load exterior."
                     " Uniform columns exclude neighbor coupling. Compare fixed absolute probes and common shifted depth.",
        gates="Development screen only. All levels must pass 5% impulse, raw peak, 0.8ms peak and curve checks"
              " with floors 1e-4Ns and 0.1N. Both histories require >1e-4Ns, <=110N peak, strain <.35,"
              " >=1N continuously for 40ms. Signed reversal with >1N RMS margin at all levels."
              " The elastic scale for residual height is reported separately. No sensor noise floor assumed.",
        force_goal_N=[60.,100.],time_shifted_histories=HISTORIES,
        tensor_axes="states [pair,history,c/q1/q2], load_budget [pair,first/second,field],"
                    " values [level,pair,history,query,metric], bins [pair,history,query,200] finest only,"
                    " load [level,pair,history,60/100N,field]. Comparisons use full precision.",
        shear_model="Vector fabric increment da=(p/100kPa)*(du-a*|du|)/ell - a*dt/tau."
                    " Friction opposes sliding with coefficient 0.5*(1+beta*a.dot(direction))"
                    " and tanh(speed/0.01). Zero stored shear energy, dissipation is resisting work."
                    " Assumed normal-independent friction feedback to drag only, no vertical coupling.",
        shear_protocol="XY motion of RR used as an imposed belt stroke under the measured pressure."
                       " It does not measure actual slip. Mirror both XY components. Pressure-controlled"
                       " 100N*sin^2, travel +/-8mm over 160ms. Compare +/- preparations by +/- query interaction."
                       " Require both mirrored gaps >5mJ and 5% normalized interaction and <=5% level variation.",
        shear_axes=["length_then_lifetime","trace","200/100/50us","age","beta -0.25/0/+0.25",
                    "observed/mirrored/no shear","positive/negative","field"],
        lengths_m=SHEAR_LENGTHS,lifetimes_s=SHEAR_TIMES,shear_fields=SHEAR,
        calibrated=False,M1=False,M2=False,G1=False,G2=False,formal_training_allowed=False,
        scope="Constructed numerical media, plate histories and belt shear. No calibrated grain, actuator,"
              " coupling, independent preparation batch, real soil or closed-loop claim.")


def main():
    if not os.getenv("W61_SLOTS") or os.getenv("CODEX_HOOK")!="0":
        raise RuntimeError("W61 lease required")
    OUT.mkdir(exist_ok=False,parents=True)
    spec=protocol()
    put(OUT/"issued.json",spec)
    done={}; errors={}
    def mark(stage,**more):
        put(OUT/"status.json",dict(id=ID,source=spec["source"],pid=os.getpid(),state=stage,
            at=time.time(),valid=len(done),finished_blocks=list(done),issues=list(errors),**FLAGS,**more))
    mark("source")
    paths,roster=sources()
    if not paths:
        raise ValueError("no usable source pulse")
    put(OUT/"roster.json",roster)
    try:
        mark("direction",unique_traces=len(paths))
        panel=direction(paths)
        put(OUT/"direction.json",panel)
        done["direction"]={k:v for k,v in panel.items() if k!="rows"}
        done["direction"]["summary_sha256"]=digest(OUT/"direction.json")
    except Exception:
        errors["direction"]=traceback.format_exc()
    for name,values in LAWS.items():
        try:
            mark("pressure_preparation",model=name)
            law=np.array(values)
            rows,states,match,budget=normal_preparations(paths,law)
            data=[]; bins=[]; loads=[]
            for us,nr in LEVELS:
                mark("query",model=name,dt_us=us,annuli=nr,completed_levels=len(data),
                    attempted=len(rows),matched=int(match.sum()))
                y,b,f=evaluate(states,law,us,nr)
                data.append(y);bins.append(b);loads.append(f)
            y,f=np.array(data),np.array(loads)
            report=summarize(rows,match,y,bins,f)
            report["max_preparation_balance_error_J"]=float(abs(budget[:,:,-1]).max())
            report["file_sha256"]=save(name,states=states,load_budget=budget,match=match,values=y,
                    bins=bins[-1],load=f)
            put(OUT/(name+".json"),rows)
            report["rows_sha256"]=digest(OUT/(name+".json"))
            if name=="cap_geometry_only":
                # H>0, J1=J2=0 means free height is a sufficient state.
                err=float(np.max(abs(y[:,match,0,:,0]-y[:,match,1,:,0]))) if match.any() else None
                report["matched_equivalence_error_Ns"]=err
                if err is None or err>1.e-8 or report["flips"]:
                    raise ArithmeticError("geometry negative control")
            done[name]=report
            put(OUT/(name+"-result.json"),report)
            del data,bins,loads,y,b,f
        except Exception:
            errors[name]=traceback.format_exc()
    status="done" if not errors else "issue"
    result=dict(spec,state=status,ok=not errors,passed=False,valid=len(done),finished_unix=time.time(),
        native_records=len(roster),complete_records=sum(v["trace"] is not None for v in roster),
        unique_traces=len(paths),unique_pressure_count=len({v["normal_sha256"] for v in roster if v["trace"] is not None}),
        raw_foot_slip_measured=False,real_shear_preparations=0,
        parent_count=len(set(r["parent"] for r in roster)),roster_sha256=digest(OUT/"roster.json"),
        results=done,issues=errors)
    put(OUT/"summary.json",result)
    mark(status,summary_sha256=digest(OUT/"summary.json"))
    print(json.dumps(dict(state=status,valid=len(done),errors=errors)),flush=True)
    if errors:
        raise SystemExit(2)


if __name__=="__main__":
    main()
