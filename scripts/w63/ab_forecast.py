"""Matched-information robot trajectory forecasting, committed boundaries and whole-trajectory calibration."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

from w63.ab_jobs import DEV,SEEDS,p1id
from w62.material.revisit_data import soft_mask
from w62.material.revisit_models import identify
from w63.ab_material import WEIGHTS
from w62.material import revisit_models
from w62.motion.world import read,save

STORE=Path('work/w63/jobs')
METHODS=('frozen_PANN','spectrum_nnls','conditional_lowrank','embedding','world_response','hold_last','age_only')
HORIZONS=(.002,.008,.020,.100)
revisit_models.WEIGHTS=WEIGHTS


def source_rows(path):
    frames=[]
    for boundary,act in zip(sorted(path.glob('material-*.npz')),sorted(path.glob('actuation-*.npz')),strict=True):
        with np.load(boundary) as f, np.load(act) as a:
            xyz=f['foot'];sig=a['signal']
            # Completed 5 kHz samples. Material and actuator writers share these physical clocks.
            if len(xyz)!=len(sig) or np.max(np.abs(xyz[:,1]-sig[:,0]))>4e-6:
                raise ValueError(f'Actuation/boundary physical clocks diverge in {path}')
            rows=np.c_[xyz[9::10,1],xyz[9::10,6:30],sig[9::10,27:37:3]]
            frames.extend(rows)
    arr=np.asarray(frames)
    return arr[:,0],arr[:,1:13].reshape(-1,4,3),arr[:,13:25].reshape(-1,4,3),arr[:,25:29]


def support_rows(path):
    with np.load(path/'support.npz') as z:
        rows=[dict(dt=.008,xy=xy,bottom=b,fz=f,soft=s) for xy,b,f,s in
              zip(z['xy'][3::4],z['bottom'][3::4],z['fz'][3::4],z['soft'][3::4])]
    i=next((j for j,r in enumerate(rows) if np.any(r['soft'] & (r['fz']>1))),None)
    return rows,([] if i is None else rows[i:i+30])


class Simple:
    def __init__(self,method,nominal=None):
        self.method=method;self.nominal=nominal;self.latest=np.zeros(4)
    def value(self,xyz,dt):
        if self.method=='hold_last':return self.latest.copy(),None,None
        from w62.material.belief import SOLE,SCALE,THICKNESS
        depth=np.maximum(-xyz[:,2],0.)
        residual=0.
        if self.public_release is not None:
            now,release,target=self.public_release
            r=np.asarray(target['rectangles']);hits=np.any(np.all((xyz[:,:2,None]>=r[:,:2].T[None,:,:])&
                                               (xyz[:,:2,None]<=r[:,2:].T[None,:,:]),axis=1),axis=1)
            residual=.0004*np.exp(-max(0.,now+dt-release)/1.2)*hits
        val=self.nominal*SCALE*SOLE/THICKNESS*np.maximum(depth-residual,0.)
        return np.where(soft_mask(xyz[:,:2]),val,0.),None,None
    def advance(self,xyz,dt):return self.value(xyz,dt)[0]


def fitted(method,rows):
    if method in ('hold_last','age_only'):
        from w62.material.belief import SpectrumPrior
        spectrum=SpectrumPrior(WEIGHTS,6111)
        c=spectrum.normal_spectrum(np.zeros(3))
        f=Simple(method,c[0]+sum(c[1:]*spectrum.tau/(spectrum.tau+.008)))
        f.public_release=None
        return f,dict(fitted_params=0)
    if method!='frozen_PANN' and not rows:
        return None,dict(reason='no_bearing_support')
    return identify(method,rows)


def phase(f,prior,leg,has_release,reload_foot):
    if f[leg]>=1 and prior[leg]<1:return 4 if has_release and leg==reload_foot else 0
    if f[leg]<1 and prior[leg]>=1:return 2
    return 1 if f[leg]>=1 else 3


def compare(support,path,out,method):
    ts,xyz,v,fz=source_rows(path);ss,sx,sv,sf=source_rows(support)
    history,rows=support_rows(support)
    result=read(path/'result.json');target=result['registered_target'];release=None if target is None else target['release_s']
    save_name=out/(path.name+'-'+method+'.npz')
    t0=time.monotonic()
    native_meta={}
    start=0;error=None;forecast=[];recon=[];foot_xyz=[];labels=[];force=[];bearing=[];segment=[];times=[]
    field=None
    try:
        field,native_meta=fitted(method,rows)
        if field is None:raise ValueError(native_meta['reason'])
        # Advance from virgin using the entire measured prefix. Fit proposals never see query frames.
        for p,f in zip(sx[3::4],sf[3::4]):
            field.advance(p,.008)
            if isinstance(field,Simple):field.latest=f.copy()
        for i in range(3,len(ts),4):
            start=i
            if isinstance(field,Simple):
                field.public_release=(ts[i],release,target) if release is not None and release<=ts[i] else None
            prediction=field.advance(xyz[i],.008)
            if isinstance(field,Simple):field.latest=fz[i].copy()
            if (i-3)%40!=0 or i+50>=len(ts):continue
            # Current reconstruction gets the measured boundary. Each future query receives only
            # current kinematics extrapolated to the requested time and the already available model state.
            local=[]
            for h in HORIZONS:
                predicted=xyz[i]+h*v[i];ext=(-predicted[:,2]>.0010000001)&soft_mask(predicted[:,:2])
                allowed=predicted.copy();allowed[ext,0]=-10.
                value=field.value(allowed,h)[0]
                value[ext]=np.nan
                local.append(value)
            forecast.append(local);recon.append(prediction);times.append(ts[i]);foot_xyz.append(xyz[i]+np.array(HORIZONS)[:,None,None]*v[i])
            labels.append(np.stack([xyz[i+round(h/.002)] for h in HORIZONS]))
            force.append(np.stack([fz[i],*[fz[i+round(h/.002)] for h in HORIZONS]]))
            bearing.append(np.stack([soft_mask(xyz[i+round(h/.002),:,:2]) for h in (0,*HORIZONS)]))
            segment.append([[phase(fz[i+k],fz[i+k-1],leg,release is not None and ts[i+k]>=release,3)
                            for leg in range(4)] for k in (0,*[round(h/.002) for h in HORIZONS])])
    except (ValueError,ArithmeticError,RuntimeError) as exc:
        error=dict(error=type(exc).__name__,detail=str(exc),elapsed_at_s=float(ts[start]) if len(ts) else None)
    y=np.array(force).reshape(-1,5,4);m=np.array(bearing,bool).reshape(-1,5,4)
    p=np.concatenate([np.array(recon).reshape(-1,1,4),np.array(forecast).reshape(-1,4,4)],axis=1)
    stage=np.array(segment,int).reshape(-1,5,4)
    np.savez_compressed(save_name,t=times,force_true=y,force_prediction=p,soft=m,phase=stage,
           actual_xyz=np.array(labels),predicted_xyz=np.array(foot_xyz))
    scores={}
    for j,h in enumerate((0,*HORIZONS)):
        valid=m[:,j]&(y[:,j]>1.)
        sel=valid&np.isfinite(p[:,j])
        scores[str(h)]=dict(requested=int(valid.sum()),scored=int(sel.sum()),
         abs_sum=float(abs(y[:,j]-p[:,j])[sel].sum()),sq_sum=float(((y[:,j]-p[:,j])[sel]**2).sum()))
    return dict(method=method,branch=path.name,eligible_publications=max(0,1+(len(ts)-54)//40),
                processed_publications=len(times),fit=native_meta,source_missing=result['source_missing'],
                scores=scores,failure=error,wall_s=time.monotonic()-t0,raw=str(save_name),
                parent_receipt_sha256=hashlib.sha256((path/'result.json').read_bytes()).hexdigest())


def jobs(root):
    jobs=[]
    for mat in DEV:
        for seed in SEEDS:
            for case in ('A','B'):
                parent=p1id(mat,seed,case)
                job=f'a-robot-m{mat}-s{seed}-{case}'
                jobs.append(dict(id=job,lane='A',slots=1,deps=[parent],scratch_gib=.2,
                           argv=[sys.executable,'-m','w63.ab_forecast',job,parent,str(mat)]))
    deps=[j['id'] for j in jobs]
    jobs.append(dict(id='a-robot-selector',lane='A',slots=1,deps=deps,scratch_gib=.05,
             argv=[sys.executable,'-m','w63.ab_forecast','a-robot-selector']))
    return jobs


def selection():
    reports=[read(p) for p in sorted(STORE.glob('a-robot-m*/receipt.json'))]
    if len(reports)!=16:raise ValueError('Whole development matrix not available')
    summary={}
    errors={s:{m:[] for m in METHODS} for s in DEV}
    for rep in reports:
        for row in rep['forecasts']:
            with np.load(row['raw']) as a:
                truth=a['force_true'][:,2];pred=a['force_prediction'][:,2]
                ok=a['soft'][:,2]&(truth>1.)&np.isfinite(pred)
                if ok.any():errors[rep['specimen']][row['method']].append(np.abs(pred-truth)[ok])
    for method in METHODS:
        held={}
        for s in DEV:
            values=errors[s][method];others=[x for m in DEV if m!=s for x in errors[m][method]]
            if not values or not others:continue
            err=np.concatenate(values);radius=float(np.quantile(np.concatenate(others),.95))
            held[str(s)]=dict(mean_abs_N=float(err.mean()),q95_other_specimens_N=radius,coverage=float(np.mean(err<=radius)))
        vals=[q['mean_abs_N'] for q in held.values()]
        summary[method]=dict(per_development_material=held,mean_absolute_N=float(np.mean(vals)) if len(vals)==4 else None)
    # Keep the same requested denominator across methods. Missing model forecasts cannot improve ranking.
    total={m:[sum(z['scores']['0.008'][field] for rep in reports for z in rep['forecasts'] if z['method']==m)
              for field in ('requested','scored')] for m in METHODS}
    ref=total['hold_last']
    available=[m for m in METHODS if summary[m]['mean_absolute_N'] is not None and total[m]==ref]
    selected=min(available,key=lambda m:summary[m]['mean_absolute_N']) if available else None
    return dict(training_events=0,physics_steps=0,development_selection=selected,scores=summary,
                coverage_denominators=total,selection_metric='mean per-material 8ms bearing MAE on complete P1 robot trajectories with common coverage',
                independent_calibration='held-development-material coverage, no heldout use')


if __name__=='__main__':
    from w62.motion.world import save
    job=sys.argv[1];out=STORE/job
    if job=='a-robot-selector':
        receipt=selection()
    else:
        parent=STORE/sys.argv[2];r=read(parent/'receipt.json')
        records=[compare(parent/'support',Path(row['result']).parent,out,method) for row in r['queries'] if row['query_steps']
                 for method in METHODS]
        receipt=dict(specimen=int(sys.argv[3]),parent=str(parent),forecasts=records,
                     input_denominator=len(r['queries']),real_queries=0,physics_steps=0,policy_updates=0)
    save(out/'receipt.json',dict(receipt,id=job,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))

