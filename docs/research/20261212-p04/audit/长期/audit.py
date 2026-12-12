"""Read-only post-hoc audit. Only aggregate arrays traverse SSH in memory.
No physics, fitting, remote writes, or experiments. Run from any directory.
"""
import json
import argparse
import subprocess
import hashlib
import io
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
BASE = 'cbd395d8dc83464fbbd9192b71e611ebc03f86f1'
DEFAULT_REPO = str(OUT.parents[4])
FILES = ['soil_core','soil_panel','soil_test','soil_learn','soil_audit','history_medium_law']
P = Path('/root/autodl-tmp')
B = {5:'4af6071a63aa',6:'ce85451ff4dc',7:'d94612c47307',8:'d9388a077e71'}
def sha(s): return hashlib.sha256(s).hexdigest()
def read_anchors(repo):
    def show(path):
        return subprocess.check_output(['git','-C',str(repo),'show',BASE+':'+path])
    all_bytes = {i:show(f'results/terrain_memory/p03/resume/observed/B0{i}.json') for i in B}
    scripts = {k:sha(show('scripts/p03/'+k+'.py')) for k in FILES}
    refs = {i:json.loads(data) for i,data in all_bytes.items()}
    return refs,{i:sha(data) for i,data in all_bytes.items()},scripts

# All files are opened in read-only mode. No source modules, solver or framework imported.
REMOTE = r'''
import sys, json, hashlib, io
from pathlib import Path
import numpy as np
def read(h,path):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h, path
    if path.suffix=='.json': return json.loads(b)
    return np.load(io.BytesIO(b),allow_pickle=False)
r={i:Path('/root/autodl-tmp')/('MCP-RL-p03-'+s)/'work/p03'/('P03-dev-B0'+str(i)) for i,s in branches.items()}
ref={i:read(h,r[i]/'summary.json') for i,h in digests.items()}
assert ref[6]['preparation']==digests[5] and ref[7]['observations']==digests[6]
roster=read(ref[5]['roster_sha256'],r[5]/'roster.json')
rr={q['trace']:q['parent'] for q in roster if q['trace'] is not None}
assert set(rr)==set(range(15)) and all(rr[q['trace']]==q['parent'] for q in roster)
out={'parent':np.array([rr[i] for i in range(15)])}
for name in sorted(ref[5]['models']):
    src=ref[6]['results'][name]
    assert src['preparation']==ref[5]['models_completed'][name]['sha256']
    with read(src['preparation'],r[5]/(name+'.npz')) as f:
        assert f['admitted'].all() and f['prepared'].all()
        out[name+'_state']=f['state']
        out[name+'_forceRMS']=np.sqrt((((f['force_N'][:,1:]-f['force_N'][:,:1])**2).sum(-1))/f['lengths'][:,None])
    with read(src['scores_sha256'],r[6]/(name+'.npz')) as f:
        out[name+'_scores']=f['scores'][:,:,:,:,:21]
        out[name+'_mask']=f['admissible'][...,:21]
        b=f['bins']
        if b.size:
            b=b[...,:21,:]
            out[name+'_rmsBins']=np.sqrt(((b[:,:,1:]-b[:,:,:1])**2).mean(-1))
        else: assert src.get('reuse')
    with read(src['shear']['sha256'],r[6]/(name+'-shear.npz')) as f:
        out[name+'_work']=f['raw'][...,2]
        out[name+'_x']=f['raw'][:,:,2,:,2,0,0,0]
out['diag']=np.array(json.dumps(read(ref[8]['diagnostics_sha256'],r[8]/'materials.json')))
with read(ref[7]['cohort_sha256'],r[7]/'cohort.npz') as q:
    co={k:q[k] for k in ('law','parent','variant','clock','trace','physics','truth','admissible')}
seen=np.zeros(len(co['trace']),int)
peaks=np.zeros((19,len(seen)))
errs=np.zeros((19,len(seen),21,2))
for stem,expected in sorted(ref[7]['outcomes'].items()):
    item=read(expected,r[7]/(stem+'.json'))
    with read(item['prediction_sha256'],r[7]/(stem+'.npz')) as pred:
        I,J=pred['train'],pred['test']
        assert not set(co['trace'][I])&set(co['trace'][J])
        assert set(co['parent'][J])=={item['held_parent']} and set(co['law'][J])=={item['held_law']}
        assert all(q['arm']==ref[7]['arms'][j%6] and q['seed']==ref[7]['seeds'][j//6] 
                   for j,q in enumerate(item['metrics'][:18]))
        fitted=pred['predictions']
        peaks[:-1,J]=fitted[:,:,10,1]
        peaks[-1,J]=co['physics'][J,10,1]
        errs[:-1,J]=fitted[...,2:]
        errs[-1,J]=co['physics'][J,:,2:]
        seen[J]+=1
assert (seen<=1).all() and (seen==1).sum()==1800
for name in sorted(set(co['law'][seen==1])):
    index=np.flatnonzero(co['law']==name)
    assert (seen[index]==1).all() and len(index)==450
    arr=np.empty((19,6,15,5))
    t,i,v=[co[k][index] for k in ('clock','trace','variant')]
    assert len(set(zip(t,i,v)))==450
    assert np.array_equal(out[name+'_scores'][-1,t,i,v,10,1],co['truth'][index,10,1])
    assert np.array_equal(out[name+'_mask'][t,i,v,10],co['admissible'][index,10])
    arr[:,t,i,v]=peaks[:,index]
    out[name+'_prediction']=arr
    common=out[name+'_mask'].all(0)
    valid=common[i,v]
    assert valid.any(1).all()
    pick=np.where(valid[None,:,:,None],errs[:,index],np.inf).argmin(2)
    truth=co['truth'][index,:,2:]
    best=np.where(valid[:,:,None],truth,np.inf).min(1)
    loss=np.take_along_axis(truth[None,:,:,:],pick[:,:,None,:],axis=2)[:,:,0,:]-best[None,:,:]
    missing=np.full((19,6,15,5,2),np.nan)
    missing[:,t,i,v]=loss
    assert np.isfinite(missing).all()
    out[name+'_wait_loss']=missing.mean(1)
b=io.BytesIO()
np.savez_compressed(b,**out)
sys.stdout.buffer.write(b.getvalue())
'''

def collect(digests,host):
    source = f'branches={B!r}\ndigests={digests!r}\n' + REMOTE
    cmd='export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; exec nice -n 18 /root/autodl-tmp/MCP-RL-p03-ce85451ff4dc/work/envs/d57/bin/python -B -'
    raw=subprocess.check_output(['ssh','-T','-o','BatchMode=yes',host,cmd],input=source.encode())
    with np.load(io.BytesIO(raw),allow_pickle=False) as f: return dict(f)

def tidy(v):
    if isinstance(v,np.ndarray): return tidy(v.tolist())
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,dict): return {str(k):tidy(t) for k,t in v.items()}
    if isinstance(v,(list,tuple)): return [tidy(x) for x in v]
    return v

def table(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows: w.writerow(tidy(row))

def quant(x):
    x=np.asarray(x)
    return dict(n=x.size,min=x.min(),median=np.median(x),mean=x.mean(),p95=np.percentile(x,95),max=x.max()) if x.size else None

# Reconstruct E[(F - A*g)^2] from the 60N and 100N metrics. The original
# sin^2 pulse has mean(g^2)=3/8 exactly on each full discrete cycle.
def coeffs(score):
    x=score[...,0]**2-60**2*.375
    y=score[...,1]**2-100**2*.375
    b=(y-x)/40.
    return x-60*b,b

def envelope(score,edge=110):
    # score shape: histories, actions, 2
    # Piecewise-linear lower envelope after dropping common quadratic term
    a,b=coeffs(score)
    ans=[]
    for h in range(len(a)):
        d=b[h,:,None]-b[h,None,:]
        e=a[h,None,:]-a[h,:,None]
        # winner i iff d[i,j] * A <= e[i,j] for all j
        crossing=np.divide(e,d,out=np.zeros_like(e),where=abs(d)>1e-12)
        lo=np.maximum(0,np.where(d< -1e-12,crossing,-np.inf).max(1))
        hi=np.minimum(edge,np.where(d> 1e-12,crossing,np.inf).min(1))
        ok=(hi>lo+1e-10)&~((abs(d)<=1e-12)&(e< -1e-9)).any(1)
        units=sorted((lo[i],hi[i],i) for i in np.flatnonzero(ok))
        assert abs(sum(y-x for x,y,i in units)-edge)<1e-5
        ans.append(units)
    return ans,(a,b)

def disagreement(score):
    # Exact length (up to tie tolerance); best midpoint is a lower bound.
    if np.array_equal(score[0],score[1]): return 0.,0.,0.,0.,None
    (p,q),(a,b)=envelope(score)
    total=0.; mid_gain=0.; upper=0.; windows=0; example=None
    for u,v,i in p:
        for w,z,j in q:
            if i==j: continue
            lo,hi=max(u,w),min(v,z)
            if hi-lo<=1e-9: continue
            total+=hi-lo; windows+=1
            k=256
            x=lo+(hi-lo)*(np.arange(k)+.5)/k
            c=np.sqrt(np.maximum(a[...,None]+b[...,None]*x+.375*x*x,0))
            assert (c[0,i]<=c[0].min(0)+1e-7).all() and (c[1,j]<=c[1].min(0)+1e-7).all()
            gain=(c.mean(0).min(0)-c.min(1).mean(0)).max()
            if gain>mid_gain:
                mid_gain=gain;example=(lo,hi,i,j)
            # A fixed winner at the midpoint provides a uniform upper bound
            # by Lipschitz constant sqrt(3/8) for each RMSE.
            upper=max(upper,gain+np.sqrt(.375)*(hi-lo)/k)
    return total,mid_gain,upper,windows,example

def fixed(y,m,g):
    # Independent feasible menus versus common intersection of both histories
    c=y[...,4+g]
    cm=m.all(0)
    chosen=c[:,cm].argmin(1)
    full=np.where(m,c,np.inf).argmin(1)
    oracle=np.where(m,c,np.inf).min(1).mean()
    constrained=c[:,cm].min(1).mean()
    common=c[:,cm].mean(0).min()
    return full[0]!=full[1],chosen[0]!=chosen[1],common-oracle,common-constrained

def plate(name,src,ref,ages):
    y=src[name+'_scores'];m=src[name+'_mask']
    state=src[name+'_state']
    dif=state[:,1:]-state[:,:1]
    law=ref[5]['models'][name]
    # Paired, per-query decision upper bounds
    entries=[]; goals=[]; shared=[]; feasibility=[]; edges=[]; sensitivity=[]; active_caps=[]
    for t,age in enumerate(ages):
        for i in range(15):
            for v in range(1,5):
                ok=m[t,i,[0,v]]
                match=ok.all(0)
                active=np.flatnonzero(match)
                assert len(active)>=2
                pair=y[:,t,i][:,[0,v]]
                sub=pair[-1][:,match,4:6]
                winner_gap=np.sort(sub,axis=1)
                margin=(winner_gap[:,1]-winner_gap[:,0]).min(0)
                delta=sub[1]-sub[0]
                # Bound for any history-independent additive action prices,
                # at any binary prior. Equal prior reaches the worst factor.
                shift=np.ptp(delta,axis=0)
                raw=np.abs(delta).max(0)
                width,lower,upper,num,ex=disagreement(sub)
                du=dif[i,v-1]
                bins=src.get(name+'_rmsBins')
                diff_bins=bins[t,i,v-1][match] if bins is not None else np.zeros(len(active))
                key=dict(law=name,parent=src['parent'][i],trace=i,variant=v,age_s=age)
                peak=pair[:,:,:,1]
                for k in np.flatnonzero(ok[0]!=ok[1]):
                    pk=peak[:,:,k]
                    active_h=int(ok[1,k])
                    pass_pk=pk[:,active_h]
                    fail_pk=pk[:,1-active_h]
                    edges.append(dict(**key,action=k,active_v=active_h,passed_max_N=pass_pk.max(),
                      failed_max_N=fail_pk.max(),failed_min_N=fail_pk.min(),peak_gap_N=abs(np.diff(pk[-1])[0]),
                      robust_distance_N=min(110-pass_pk.max(),fail_pk.min()-110),
                      peak_level_spread_N=np.ptp(pk,axis=0).max(),
                      passed_min_s=pair[:,active_h,k,2].min(),failed_min_s=pair[:,1-active_h,k,2].min(),
                      change100=bool(np.any(np.where(ok,pair[-1,:,:,5],np.inf).argmin(-1)==k))))
                threshold=np.stack([law[1]+law[2]*state[i,[0,v],0],
                         law[7]+law[8]*state[i,[0,v],1] if law[8]>0 else np.full(2,1e30)])*.001
                hit=(peak[-1,None,:,:]>threshold[:,:,None]).any(1)
                latent=hit.any(0)
                sampled=abs(pair[-1,1,:,5]-pair[-1,0,:,5])
                active_caps.append(dict(**key,common=match.sum(),hit_c=(match&hit[0]).sum(),
                    hit_h=(match&hit[1]).sum(),below_both=(match&~latent).sum(),
                    leak_max_N=sampled[match&~latent].max(initial=0.),
                    above_hit_max_N=sampled[match&latent].max(initial=0.)))
                details=dict(active=len(active),asymmetric_actions=int((ok[0]!=ok[1]).sum()),
                    delta_split_um=abs(du[0])*50000.,threshold_c_shift_N=abs(du[0])*law[2]*.001,
                    threshold_h_shift_N=abs(du[1])*law[8]*.001,
                    binned_max_force_rms_N=diff_bins.max(),
                    binned_any_target_upper_N=np.sort(diff_bins)[-2:].sum()/4.,
                    sweep_width_N=width,sweep_intervals=num,midpoint_gain_N=lower,
                    sweep_gain_bound_N=upper,
                    largest_gain_window_N=[ex[0],ex[1],int(active[ex[2]]),int(active[ex[3]])] if ex else None)
                entries.append(dict(**key,**details))
                for g,target in enumerate((60,100)):
                    unf,chg,ev,shared_gain=fixed(pair[-1],ok,g)
                    base=int(active[sub[0,:,g].argmin()])
                    prod=pair[:,:,match,4+g]
                    order=prod[:,:,:,None]-prod[:,:,None,:]
                    no_floor=(order[-1,0]>1e-9)&(order[-1,1]< -1e-9)
                    strong=np.all((order[:,0]>1.)&(order[:,1]<-1.),axis=0)
                    mult=(prod[:,0].argmin(-1)!=prod[:,1].argmin(-1)).sum()
                    lvlchg=np.any(prod.argmin(-1)!=prod.argmin(-1)[-1])
                    gaps=np.minimum(order[-1,0],-order[-1,1])
                    goals.append(dict(**key,target_N=target,common_actions=len(active),
                        best=base,winner_changed=chg,raw_order_flips=no_floor.sum(),robust_flips=strong.sum(),
                        best_flip_margin_N=gaps.max(),registered_gain_N=shared_gain,
                        mask_aware_winner_changed=unf,mask_aware_gain_N=ev,
                        winner_change_levels=mult,level_sensitive_winner=lvlchg,
                        score_max_change_N=raw[g],history_contrast_N=shift[g],
                        price_oracle_upper_N=shift[g]/4.,minimum_runner_up_gap_N=margin[g]))
            for target,g in [(60,0),(100,1)]:
                score=y[-1,t,i,:,:,4+g]
                ok=m[t,i]
                common=ok.all(0)
                best=np.where(ok,score,np.inf).argmin(-1)
                loss=np.where(ok,score,np.inf).min(-1)
                shared.append(dict(law=name,parent=src['parent'][i],trace=i,age_s=age,target_N=target,
                    common_actions=common.sum(),winners=len(set(best)),same_best=len(set(best))==1,
                    fixed_gain_N=(score[:,common].mean(0).min()-loss.mean()) if common.any() else None,
                    best=best[0]))
        d=y[-1,t]
        for k in range(21):
            level=y[:,t,:,:,k]
            feasibility.append(dict(law=name,age_s=age,action=k,valid=m[t,:,:,k].sum(),
                peak_above110=(level[...,1]>110.).any(0).sum(),
                duration_below40ms=(level[...,2]<.04-1e-12).any(0).sum(),
                zero_impulse=(level[...,0]<=1e-4).any(0).sum(),
                excess_strain=(level[...,3]>=.35).any(0).sum(),
                peak_min_N=d[:,:,k,1].min(),peak_max_N=d[:,:,k,1].max()))
    for err in (0.,.01,.05,.1,.25,.5,1.,2.,5.):
        guard=m & (y[...,1].max(0)<=110.-err)
        for g,target in enumerate((60,100)):
            score=y[-1,...,4+g]
            a=np.stack([np.broadcast_to(guard[:,:,:1],guard[:,:,1:].shape),guard[:,:,1:]],axis=3)
            S=np.stack([np.broadcast_to(score[:,:,:1],score[:,:,1:].shape),score[:,:,1:]],axis=3)
            common=a.all(axis=3)
            exists=common.any(-1)
            choice=np.where(a,S,np.inf).argmin(-1)
            oracle=np.where(a,S,np.inf).min(-1).mean(-1)
            best=np.where(common,S.mean(-2),np.inf).min(-1)
            changed=(choice[...,0]!=choice[...,1])&exists
            gain=best[exists]-oracle[exists]
            sensitivity.append(dict(law=name,error_N=err,target_N=target,evaluable=exists.sum(),
                changed=changed.sum(),gain_sum_N=gain.sum(),gain_max_N=gain.max(initial=0.)))
    return entries,goals,shared,feasibility,edges,sensitivity,active_caps

def shear(name,src,ages):
    work=src[name+'_work'] # 60,2,3,6,3,3,2
    x=src[name+'_x']
    assert work.shape==(60,2,3,6,3,3,2)
    assert (np.abs(work[...,0,0]-work[...,1,1])<1e-11).all()
    assert (np.abs(work[...,0,1]-work[...,1,0])<1e-11).all()
    rows=[]
    for i in range(15):
        for v in range(5):
            k=i*4+max(0,v-1);j=int(v>0)
            w=work[k,j];s=x[k,j]
            for t,a in enumerate(ages):
                # query sign +/- in final dimension, mirrored preload in penultimate
                values=w[-1,t,:,:2,:]
                costs=values[2]
                gap=costs.mean(0).min()-costs.min(1).mean()
                blind=values[[0,2]].mean(0)
                beta_blind=blind.mean(0).min()-blind.min(1).mean()
                da=w[:,t,2,0,0]-w[:,t,2,0,1]
                assert abs(beta_blind)<1e-12
                assert abs(abs(da[-1])/2-gap)<1e-12
                assert np.ptp(values[1])<1e-10
                alt=np.array([work[k,0,-1,t,2,0],work[k,j,-1,t,2,0]])
                rows.append(dict(law=name,parent=src['parent'][i],trace=i,variant=v,age_s=a,
                    preload_x=s[t],coupling=.25,diagonal_J=costs[0,0],opposite_J=costs[0,1],
                    gap_mJ=gap*1000,unknown_beta_mJ=beta_blind*1000,
                    pressure_only_gain_mJ=(alt.mean(0).min()-alt.min(1).mean())*1e3,
                    pressure_only_switch=int(alt[0].argmin()!=alt[1].argmin()),
                    cheaper_query=int(costs[0].argmin()),step_error_uJ=np.ptp(da)*1e6))
    return rows

def wait_audit(src,laws,ref):
    rows=[]
    for law in laws:
        params=ref[5]['models'][law]
        for i,v in np.ndindex(15,5):
            c,h,q,r=src[law+'_state'][i,v]
            t=np.asarray(ref[5]['ages_s'])
            height=50000.*(c+h+q*np.exp(-t/params[5])+r*np.exp(-t/params[6]))
            active=src[law+'_mask'][:,i,v]
            common=active.all(0)
            for j,target in enumerate((60,100)):
                L=src[law+'_scores'][:,:,i,v,:,4+j]
                full=np.where(active,L[-1],np.inf)
                selected=full.argmin(-1)
                info=dict(law=law,parent=src['parent'][i],trace=i,variant=v,target_N=target,
                    range_height_um=np.ptp(height),across_all=common.sum(),best_changes=int(np.ptp(selected)>0),
                    separate_best=selected.tolist(),common_best=None,common_changed=None,
                    wait_gain_N=None,menu_gain_N=None,robust_pair=False,robust_earliest_latest=False)
                if common.any():
                    costs=L[:,:,common]
                    best=costs[-1].argmin(-1)
                    fixed=costs[-1].mean(0).min()
                    info.update(common_best=np.flatnonzero(common)[best].tolist(),
                        common_changed=bool(np.ptp(best)>0),
                        wait_gain_N=fixed-costs[-1].min(1).mean(),
                        menu_gain_N=fixed-full.min(1).mean())
                    if np.ptp(best)>0 and (costs.argmin(-1)==best).all():
                        p=costs[:,:,best]
                        margin=p-np.diagonal(p,axis1=1,axis2=2)[...,None]
                        pair=(margin>1.).all(0)
                        info.update(robust_pair=bool((pair&pair.T).any()),
                                    robust_earliest_latest=bool(pair[0,-1] and pair[-1,0]))
                rows.append(info)
    table('wait.csv',rows)
    return {str(v):dict(N=len(rr),common=sum(r['across_all']>=1 for r in rr),
                        common2=sum(r['across_all']>=2 for r in rr),
                        common_changes=sum(bool(r['common_changed']) for r in rr),
                        menu_changes=sum(r['best_changes'] for r in rr),robust=sum(r['robust_pair'] for r in rr),
                        wait_gain=quant([r['wait_gain_N'] for r in rr if r['wait_gain_N'] is not None]),
                        menu_gain=quant([r['menu_gain_N'] for r in rr if r['menu_gain_N'] is not None]))
            for v in ['original','all'] for rr in [[r for r in rows if v=='all' or r['variant']==0]]}

def score_wait(src,laws,ref):
    with (OUT/'wait.csv').open(encoding='utf-8-sig') as stream:
        oracle={(r['law'],int(r['trace']),int(r['variant']),int(r['target_N'])):float(r['wait_gain_N'])
                for r in csv.DictReader(stream)}
    out=[]
    for l in laws:
        if not l.startswith('dual_'): continue
        for k,loss in enumerate(src[l+'_wait_loss']):
            arm='calibrated_model' if k==18 else ref[7]['arms'][k%6]
            seed=None if k==18 else ref[7]['seeds'][k//6]
            for i in range(15):
                for g,target in enumerate([60,100]):
                    gain=np.array([oracle[l,i,v,target] for v in range(5)])
                    d=gain-loss[i,:,g]
                    out.append(dict(law=l,trace=i,parent=src['parent'][i],target_N=target,
                       arm=arm,seed=seed,anchor_gain_N=gain[0],anchor_regret_N=loss[i,0,g],
                       anchor_vs_fixed_N=d[0],mean_gain_N=gain.mean(),mean_regret_N=loss[i,:,g].mean(),
                       mean_vs_fixed_N=d.mean(),best_count=(d>1e-8).sum(),worst_count=(d< -1.e-8).sum()))
    table('wait_prediction.csv',out)

def prediction_audit(src,laws,ref):
    names = [k for k in laws if k.startswith('dual_')]
    mask=np.stack([src[k+'_mask'][...,10] for k in names])
    true=np.stack([src[k+'_scores'][-1,:,:,:,10,1] for k in names])
    mx=np.stack([src[k+'_scores'][:,:,:,:,10,1].max(0) for k in names])
    assert np.array_equal(mask,mx<=110.)
    pred=np.stack([src[k+'_prediction'] for k in names],axis=1)
    split=mask[:,:,:,1:]!=mask[:,:,:,:1]
    assert split.sum()==27
    def report(p,arm,seed,cut):
        a=p<=cut
        diff=a[:,:,:,1:]!=a[:,:,:,:1]
        good=(a[:,:,:,1:]==mask[:,:,:,1:])&(a[:,:,:,:1]==mask[:,:,:,:1])
        e=abs(p-true)
        return dict(arm=arm,seed=seed,cut_N=cut,unique=len(p.ravel()),
                    pass_true=mask.sum(),reject_true=(~mask).sum(),
                    predicted_usable=a.sum(),false_admit=(a&~mask).sum(),false_block=(~a&mask).sum(),
                    peak_mae_N=e.mean(),peak_abs_p95_N=np.percentile(e,95),
                    pairs=split.size,actual_split=split.sum(),predicted_split=diff.sum(),
                    split_both_correct=(good&split).sum(),split_swapped=(~good&split&diff).sum(),
                    false_split=(~split&diff).sum(),delta_mae_N=np.abs((p-true)[:,:,:,1:]-(p-true)[:,:,:,:1]).mean())
    result=[]
    for k,p in enumerate(pred):
        name='calibrated_model' if k==18 else ref[7]['arms'][k%6]
        seed=None if k==18 else ref[7]['seeds'][k//6]
        for cut in (110.,109.,108.,105.,100.): result.append(report(p,name,seed,cut))
    details=[]
    # Only the calibrated-model 5-mm action, not the original pressure histories.
    for l,t,i,s in np.ndindex(mask.shape):
        details.append(dict(law=names[l],parent=src['parent'][i],trace=i,variant=s,age_s=ref[5]['ages_s'][t],
             peak_finest_N=true[l,t,i,s],peak_worst_N=mx[l,t,i,s],estimate_N=pred[-1,l,t,i,s],
             usable=mask[l,t,i,s],mask0=mask[l,t,i,0],pair_changed=mask[l,t,i,s]!=mask[l,t,i,0]))
    table('peak_probe.csv',details)
    return result

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--repo',default=DEFAULT_REPO)
    cli.add_argument('--host',default='autodl-d57')
    args=cli.parse_args()
    ref,digests,scripts=read_anchors(args.repo)
    src=collect(digests,args.host)
    diag=json.loads(str(src['diag']))
    ages=ref[5]['ages_s']
    laws=list(sorted(ref[5]['models']))
    cells=[]; goals=[]; five=[]; admission=[]; work=[]; edges=[]; sensitivity=[]; caps=[]
    info={'revision':BASE,'summaries':digests,'code_sha256':scripts,'clocks':ages,
          'actions':ref[6]['actions'],'source_parents':src['parent'],'laws':laws,
          'new_physics':0,'training_steps':0,'held_macro_B08':ref[8]['macro']['all']}
    def aggregate(name,c,g,f,w):
        def v(q,k):return np.array([r[k] for r in q])
        def stat(q,k): return quant(v(q,k))
        def total(q,k):return v(q,k).sum()
        originals=[u for u in w if u['variant']==0]
        nonoriginal=[u for u in w if u['variant']>0]
        z=dict(cell_n=len(c),goal_n=len(g),joint5_n=len(f),
            any_5_changed=sum(not a['same_best'] for a in f),
            mask_aware_changes=total(g,'mask_aware_winner_changed'),
            mask_aware_gains=stat(g,'mask_aware_gain_N'),
            changed=total(g,'winner_changed'),any_order_change=total(g,'raw_order_flips'),
            robust=total(g,'robust_flips'),max_flip_margin_N=v(g,'best_flip_margin_N').max(),
            LEVEL_any_changed=total(g,'winner_change_levels'),
            LEVEL_sensitive=total(g,'level_sensitive_winner'),
            distinct_best=np.unique(v(g,'best'),return_counts=True),
            minimum_runner_up_gap_N=stat(g,'minimum_runner_up_gap_N'),
            history_price_upper_N=stat(g,'price_oracle_upper_N'),
            max_score_diff_N=stat(g,'score_max_change_N'),
            amount_shift_over_2N= (v(g,'history_contrast_N')>2.).sum(),
            asymmetry=total(c,'asymmetric_actions'),split_um=stat(c,'delta_split_um'),
            threshold_c_shift_N=stat(c,'threshold_c_shift_N'),threshold_h_shift_N=stat(c,'threshold_h_shift_N'),
            binned_any_target_upper_N=stat(c,'binned_any_target_upper_N'),
            sweep_nonzero_n=(v(c,'sweep_width_N')>0.).sum(),
            sweep_width_N=stat(c,'sweep_width_N'),sweep_change_fraction=v(c,'sweep_width_N').mean()/110.,
            sweep_midpoint_gain_N=stat(c,'midpoint_gain_N'),sweep_gain_upper_N=stat(c,'sweep_gain_bound_N'),
            bins_ambiguous_1N=(v(c,'binned_any_target_upper_N')>.5).sum(),
            shear_preload_x=stat(originals,'preload_x'),shear_oracle_mJ=stat(originals,'gap_mJ'),
            shear_price_0001J=(v(originals,'gap_mJ')>.1).sum(),
            shear_unknown_beta_max_mJ=np.abs(v(w,'unknown_beta_mJ')).max(),
            shear_pressure_changed=total(nonoriginal,'pressure_only_switch'),
            shear_pressure_only_gain_mJ=stat(nonoriginal,'pressure_only_gain_mJ'),
            shear_max_step_error_uJ=v(w,'step_error_uJ').max())
        return z
    info['per_law']={}
    for name in laws:
        c,g,f,a,e,p,z0=plate(name,src,ref,ages)
        edges.extend(e);sensitivity.extend(p);caps.extend(z0)
        w=shear(name,src,ages)
        z=aggregate(name,c,g,f,w)
        assert z['goal_n']==diag[name]['goals'] and z['changed']==diag[name]['changed_winners']
        assert abs(z['max_score_diff_N']['max']-diag[name]['largest_abs_score_difference_N'])<1e-8
        assert abs(z['split_um']['max']-diag[name]['split_max_um'])<1e-8
        z['anchor_rms_change_N']=quant(src[name+'_forceRMS'])
        z['free_height_bound_m']=diag[name]['free_height_bound_m']
        info['per_law'][name]=z
        cells+=c;goals+=g;five+=f;admission+=a;work+=w
    info['pooled']=aggregate('all',cells,goals,five,work)
    info['wait']=wait_audit(src,laws,ref)
    score_wait(src,laws,ref)
    table('heldout_peaks.csv',prediction_audit(src,laws,ref))
    info['dual']=aggregate('dual',*([a for a in rows if a['law'].startswith('dual_')] for rows in (cells,goals,five,work)))
    # Avoid counting identical pre-shear anchors seven times.
    originals=[r for r in work if r['law']==laws[0] and r['variant']==0]
    for law in laws:
        assert np.allclose([v['diagonal_J'] for v in originals],
                  [v['diagonal_J'] for v in work if v['law']==law and v['variant']==0],rtol=0,atol=1e-12)
    info['shear_anchor_per_age']={t:quant([v['gap_mJ'] for v in originals if v['age_s']==t]) for t in ages}
    info['per_age_dual']={}
    for t in ages:
        info['per_age_dual'][t]=aggregate(t,*([a for a in rows if a['law'].startswith('dual_') and a['age_s']==t]
                for rows in (cells,goals,five,work)))
    for x,rows in [('paired.csv',cells),('targets.csv',goals),('five_way.csv',five),
                   ('feasibility.csv',admission),('shear.csv',work),('edges.csv',edges),
                   ('sensitivity.csv',sensitivity),('caps.csv',caps)]:
        table(x,rows)
    info['audit_sha256']=sha(Path(__file__).read_bytes())
    (OUT/'audit.json').write_text(json.dumps(tidy(info),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(tidy(info['pooled']),indent=2))
if __name__=='__main__': main()

