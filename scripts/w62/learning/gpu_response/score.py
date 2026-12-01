"""Score finite, native held-out trajectories and true signed E-exec counterfactuals."""
import hashlib
import time
import numpy as np
from w62.learning.actions import nominal_response
from w62.learning.gpu_response.ingest import ACTIVE,TIMES
from w62.learning.gpu_response.paths import read

NAMES=("held","state","action")
H=.125
DIV=np.sqrt(12*len(TIMES))


def ordinary(d,fold,models):
    ix=fold["test"];x=(d["state"][ix]-fold["mean"])/fold["scale"]
    est=models.predict(x,d["action"][ix],d["mode"][ix]).reshape(2,len(ix),len(TIMES),24)
    predictions=np.concatenate((np.zeros_like(est[:1]),est),0)+d["baseline"][ix][None,:,None,:]
    truth=d["future"][ix];valid=d["valid"][ix];pre=d["pre_next"][ix]
    out={}
    for plane,model in enumerate(NAMES):
        err=(predictions[plane]-truth).astype(np.float64)
        for case in ("A","B"):
            rows=d["case"][ix]==case
            for h,t in enumerate(TIMES):
                for scope,m in (("all",valid[:,h]),("before_next",pre[:,h]),("after_next",valid[:,h]&~pre[:,h])):
                    keep=m&rows;n=int(keep.sum())
                    if n:
                        a=err[keep,h]
                        out[f"{model}/{case}/{t:g}/{scope}"]=dict(events=n,
                            physical_episodes=len(set(d["episode"][ix][keep].tolist())),
                            command_per_coordinate_RMSE_rad=float(np.sqrt(np.mean((a[:,:12]*.10)**2))),
                            WBC_per_coordinate_RMSE_N=float(np.sqrt(np.mean((a[:,12:]*d["weight_quarter_N"][ix][keep,None])**2))))
    return out,predictions


def true_mode_costs(energies):
    return {str(k):float(v) for k,v in energies.items()}


def rank(estimated,truth):
    keys=sorted(truth);values=np.array([estimated[k] for k in keys]);costs=np.array([truth[k] for k in keys])
    tie=np.isclose(values,values.min(),rtol=1e-10,atol=1e-14);gap=costs[tie]-costs.min()
    return dict(estimated_mode_curvatures=true_mode_costs(estimated),measured_mode_curvatures=true_mode_costs(truth),
        least_sensitive_candidates=[k for k,t in zip(keys,tie) if t],unique_prediction=bool(tie.sum()==1),
        mean_measured_curvature_regret_across_ties=float(gap.mean()),worst_regret_across_ties=float(gap.max()),
        selected_includes_true_min=bool(np.any(np.isclose(gap,0,atol=1e-14,rtol=1e-10))))


def pair_forces(real,pred,weight):
    result=[]
    for i,t in enumerate(TIMES):
        measures={}
        for label,s,scale in (("command",slice(0,12),.1),("WBC",slice(12,24),weight)):
            ref=real[i,s]*scale;got=pred[i,s]*scale
            nr=float(np.linalg.norm(ref));ng=float(np.linalg.norm(got))
            measures[label]=dict(measured_norm=nr,predicted_norm=ng,error_norm=float(np.linalg.norm(got-ref)),
                cosine=float(np.clip(np.dot(ref,got)/(nr*ng),-1,1)) if nr>0 and ng>0 else None,
                positive_inner_product=bool(np.dot(ref,got)>0) if nr>0 and ng>0 else None)
        result.append(dict(horizon_s=float(t),**measures))
    return result


def counterfactuals(d,fold,models):
    queries=[];meta=[];output={}
    for sample in fold["anchors"]:
        ix=sample["global_index"];m=sample["measurement"];label=sample["head"]+f"/v{sample['v']:03d}"
        for arm in m["modes"]:
            mode=arm["mode"];centre=np.asarray(arm["raw_center"]);unit=np.asarray(arm["direction"])
            for sign in (-1,1):
                raw=centre+sign*H*unit
                queries.append((ix,(np.tanh(raw)*ACTIVE[mode]).astype(np.float32),mode))
                meta.append((label,mode,sign,raw))
    if not queries:return {},{}
    ix=np.array([r[0] for r in queries]);actions=np.stack([r[1] for r in queries]);modes=np.array([r[2] for r in queries])
    est=models.predict((d["state"][ix]-fold["mean"])/fold["scale"],actions,modes).reshape(2,len(ix),len(TIMES),24)
    responses=np.concatenate((np.zeros_like(est[:1]),est),0)+d["baseline"][ix][None,:,None,:]
    predictions={(label,mode,sign):responses[:,i]/DIV for i,(label,mode,sign,raw) in enumerate(meta)}
    embedded={}
    for sample in fold["anchors"]:
        i=sample["global_index"];m=sample["measurement"];label=sample["head"]+f"/v{sample['v']:03d}"
        weight=float(d["weight_quarter_N"][i]);p=np.exp(d["oldlp"][i]);truth={};cost={s:{} for s in (*NAMES,"nominal")}
        bank={k:[] for k in (*NAMES,"nominal")}
        report=dict(head=sample["head"],version=sample["v"],case=m["case"],event=m["event_id"],time_s=m["selected_start_s"],
            observation_sha256=hashlib.sha256(d["obs"][i].tobytes()).hexdigest(),reused_native_fork_steps=m["total_extra_physics_steps"],modes={})
        for arm in m["modes"]:
            mode=arm["mode"];direction=np.asarray(arm["direction"]);center=np.asarray(arm["raw_center"])
            actual=np.asarray(arm["response_slope"],float);truth[mode]=p[mode]*float(actual@actual)
            by_method={}
            for j,kind in enumerate(NAMES):
                minus=predictions[label,mode,-1][j].ravel().astype(float);plus=predictions[label,mode,1][j].ravel().astype(float)
                slope=(plus-minus)/(2*H)
                cost[kind][mode]=p[mode]*float(slope@slope)
                by_method[kind]=pair_forces((2*H*DIV*actual).reshape(5,24),(2*H*DIV*slope).reshape(5,24),weight)
                bank[kind].append(dict(mode=mode,direction=direction.tolist(),raw_center=center.tolist(),
                    response_midpoint=((minus+plus)/2).tolist(),response_slope=slope.tolist()))
            nm,np_=map(lambda raw:nominal_response(m["selected_event_context"],mode,raw,TIMES),
                       (center-H*direction,center+H*direction))
            slope=(np_-nm)/(2*H);cost["nominal"][mode]=p[mode]*float(slope@slope)
            bank["nominal"].append(dict(mode=mode,direction=direction.tolist(),raw_center=center.tolist(),
               response_midpoint=((nm+np_)/2).tolist(),response_slope=slope.tolist()))
            report["modes"][str(mode)]=dict(direction=direction.tolist(),raw_center=center.tolist(),measured_mode_probability=float(p[mode]),
                actual_native_pair_by_horizon=by_method)
        report["geometry_ranking"]={k:rank(v,truth) for k,v in cost.items()}
        output[label]=report;embedded[label]=bank
    return output,embedded

