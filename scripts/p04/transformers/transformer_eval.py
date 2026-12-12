"""Shared-window, branch-isolated readout for frozen Go2 force estimates.

The model sees x[k-H:k] and pd[k] only. Every label is used after inference.
Legacy and Transformer models use exactly the same retained decision ticks.
"""
import collections
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from force_data import cache_rows, save, sha, table, native, first_run, require, read
from force_score import (BASES, ref_prediction, point_metrics, event_summary, summarize,
                         regression_check)

FIRST=33
BATCH=1024
SPLITS=('validation','stress')
RULES={'median':1,'lower_q10':0}

def predict(net,x,pd,history,device):
    """Exactly one branch. The final valid endpoint k=n-1 stops at x[n-2]."""
    import torch
    n=len(x)
    require(0<history<=FIRST and x.shape==(n,39) and pd.shape==(n,4),'invalid feature layout')
    require(not getattr(net,'training',False),'loaded network must be in eval mode')
    out=np.full((n,4,5),np.nan,dtype=np.float32)
    if n<=FIRST:return out
    dev=torch.device(device)
    with torch.inference_mode(),torch.autocast(device_type=dev.type,enabled=False):
        obs=torch.as_tensor(x,dtype=torch.float32,device=dev)
        proxy=torch.as_tensor(pd,dtype=torch.float32,device=dev)
        view=obs.unfold(0,history,1).transpose(1,2)
        for lo in range(FIRST,n,BATCH):
            hi=min(n,lo+BATCH)
            inputs=view[lo-history:hi-history].contiguous()
            q,z=net(inputs,proxy[lo:hi])
            require(q.shape==(hi-lo,4,3) and z.shape==(hi-lo,4,2),'unexpected model output')
            require(q.dtype==torch.float32 and z.dtype==torch.float32,'evaluation must remain FP32')
            out[lo:hi]=torch.cat([q,torch.sigmoid(z)],dim=2).cpu().numpy()
    require(np.isfinite(out[FIRST:]).all(),'nonfinite predictions')
    require((np.diff(out[FIRST:,:,:3],axis=-1)>=0).all(),'unordered quantiles')
    return out

def censor(m,e):
    # Administrative sensitivity matches P04 force_negative.censor.
    if e['censored']:return 'original_censored'
    if e['end']-max(FIRST,e['lift'])<21:return 'fewer_than_21_observations_from_lift'
    if e['truth_ms'] is not None:return ''
    if e['last_touch_ms'] is None:return 'no_observed_bilateral_touchdown'
    first=m['release']+math.ceil(e['last_touch_ms']/2.)
    return 'less_than_40ms_after_touch' if first+20>=e['end'] else ''

def timing(m,held,force,ids,rule):
    """21 sampled values for detection. 201 physical samples for verification."""
    out=[];b=m['release'];n=m['n']
    for e in m['events']:
        pair=e['pair'];end=e['end'];start=max(FIRST,e['lift'])
        require(len(pair)==2 and len(set(pair))==2 and 0<=end<=n,'event range')
        reason=censor(m,e)
        ix=first_run((force[start:end,pair]>=m['threshold']).all(1),21)
        k=None if ix is None else start+ix
        detected=None if k is None else 2*(k-b)
        truth=e['truth_ms'];touch=e['last_touch_ms']
        err=None if reason or truth is None or k is None else detected-truth
        state=('censored' if reason else ('negative' if k is None else 'spurious') if truth is None
               else 'miss' if k is None else 'early' if err< -10 else 'late' if err>10 else 'within10')
        raw_ok=None if k is None else bool(held[k,pair].all())
        confirmed=None if k is None else bool(truth is not None and detected>=truth-1e-7)
        # The historical event can already have occurred while the window ending now has failed.
        eligible=None if touch is None else max(start,b+math.ceil(touch/2.)+20)
        sample=None
        if eligible is not None and eligible<end:
            j=first_run(held[eligible:end,pair].all(1),1)
            if j is not None:
                sample=2*(eligible+j-b)
                require(truth is not None and sample>=truth-1e-7,'dense label precedes ID-bound physical event')
        if k is not None:
            require(k>=FIRST and 10*k-201>=0 and 10*k<=m['raw_n'],'incomplete 5 kHz label')
        hit=state=='within10'
        out.append(dict(**ids,rule=rule,ordinal=e['ordinal'],legs='+'.join(map(str,pair)),lift_ms=e['lift_ms'],
            later_touch_ms=touch,truth_ms=truth,detected_ms=detected,error_ms=err,state=state,
            before_touch=int(k is not None and touch is not None and detected<touch),
            start_tick=start,end_tick_exclusive=end,followup_ticks=max(0,end-start),physical_budget_ms=2*max(0,end-e['lift']),
            censor_reason=reason,detection_tick=k,raw_start=None if k is None else 10*k-201,
            raw_stop_exclusive=None if k is None else 10*k,first_dense_after_touch_ms=sample,
            sustained_at_detection=raw_ok,physical_event_confirmed=confirmed,
            within10_without_sustained=bool(hit and not raw_ok),within10_before_truth=bool(hit and not confirmed),
            within10_confirmed_and_sustained=bool(hit and raw_ok and confirmed)))
    return out

def compare_event(row,ref,label):
    require((row['ordinal'],row['legs'],row['truth_ms'])==(ref['ordinal'],ref['legs'],ref['truth_ms']),'event pairing')
    require((row['state']=='censored')==(ref['state']=='censored'),'event denominator drift')
    valid=row['state']!='censored'
    for kind in ('within10','physical'):
        def good(r):return r['state']=='within10' if kind=='within10' else r['within10_confirmed_and_sustained']
        row[f'{label}_{kind}_switch']=int(good(row))-int(good(ref)) if valid else None
    row[label+'_state']=ref['state']
    row[label+'_detected_ms']=ref['detected_ms']
    row[label+'_sustained_at_detection']=ref['sustained_at_detection']

def event_stats(rows):
    out=event_summary(rows)
    candidates=[r for r in rows if r['state']!='censored' and r['detected_ms'] is not None]
    out.update(detected_uncensored=len(candidates),
        detected_without_sustained=sum(not r['sustained_at_detection'] for r in candidates),
        within10_without_sustained=sum(r['within10_without_sustained'] for r in rows),
        within10_before_truth=sum(r['within10_before_truth'] for r in rows),
        within10_confirmed_and_sustained=sum(r['within10_confirmed_and_sustained'] for r in rows),
        within10_current_sustained=sum(r['state']=='within10' and r['sustained_at_detection'] for r in rows),
        within10_lost_after_truth=sum(r['state']=='within10' and r['physical_event_confirmed'] and
                                      not r['sustained_at_detection'] for r in rows),
        censor_reasons=dict(collections.Counter(r['censor_reason'] for r in rows if r['censor_reason'])))
    out['switches']={}
    for ref in ('pd1','pd9'):
        out['switches'][ref]={}
        for target in ('within10','physical'):
            key=f'{ref}_{target}_switch'
            z=[r[key] for r in rows if r.get(key) is not None]
            out['switches'][ref][target]=dict(n=len(z),gained=z.count(1),lost=z.count(-1),
                    unchanged=z.count(0),net=sum(z))
    return out

def per_branch(m,z,pred,method,seed):
    n=m['n'];b=m['release'];t=np.arange(n)
    require(n>FIRST and pred.shape==(n,4,5) and z['sustained'].shape==(n,4),'cache branch')
    require(len(z['x'])==n and np.isfinite(pred[FIRST:,:,1]).all(),'prediction coverage')
    valid=t>=FIRST
    periods=dict(all=valid,transition=valid&z['transition'],quiet=valid&~z['transition'],
        hold200=valid&(t>=b-100)&(t<b),release1=valid&(t>=b)&(t<b+500))
    ids={k:m[k] for k in ('split','parent','branch','route','case','completed','stop')}
    ids.update(method=method,seed=seed,available_ticks=n-FIRST,post_lift_count=min(2,len(m['events'])),
        held200_available=int(n>=b and b-100>=FIRST),release1_available=int(n>=b+500))
    points=[];events=[]
    for name,mask in periods.items():
        if not mask.any():continue
        y=z['y'][mask];q=pred[mask];th=m['threshold']
        s=point_metrics(y,q,z['sustained'][mask],th)
        truth=y>=th;proposed=q[:,:,1]>=th
        for tag,proxy in [('pd1','pd'),('pd9','avg')]:
            reference=z[proxy][mask]>=th
            good=proposed==truth;baseline=reference==truth
            gain=int((good&~baseline).sum());loss=int((baseline&~good).sum())
            s.update({tag+'_gained':gain,tag+'_lost':loss,tag+'_net':gain-loss})
        points.append(dict(**ids,window=name,**s))
    baselines={tag:timing(m,z['sustained'],z[key],ids,'median') for tag,key in [('pd1','pd'),('pd9','avg')]}
    for rule,col in RULES.items():
        if not np.isfinite(pred[FIRST:,:,col]).all():continue
        scored=timing(m,z['sustained'],pred[:,:,col],ids,rule)
        for i,row in enumerate(scored):
            for label,refs in baselines.items():compare_event(row,refs[i],label)
        events.extend(scored)
    return points,events,dict(**ids,origin=m['source'],clock_sha=m['clock'],raw_n=m['raw_n'],first_tick=FIRST,
             release_tick=b,event_opportunities=len(m['events']),absent_ordinals=max(0,2-len(m['events'])),
             threshold_N=m['threshold'])

def window_switches(rows):
    return {tag:{kind:sum(r[tag+'_'+kind] for r in rows) for kind in ('gained','lost','net')}
            for tag in ('pd1','pd9')}

def split_report(pts,ev,split):
    summary,per=summarize(pts,ev,split)
    relevant=[r for r in ev if r['split']==split]
    windows=[r for r in pts if r['split']==split]
    for key,v in summary['windows'].items():
        v['switches']=window_switches([r for r in windows if r['window']==key])
    for rule,s in summary['events'].items():
        q=[r for r in relevant if r['rule']==rule]
        s.update(event_stats(q))
        s['by_ordinal']={str(i):event_stats([r for r in q if r['ordinal']==i]) for i in (1,2)}
    for key,v in summary['by_branch'].items():
        v['timing']=event_stats([r for r in relevant if r['branch']==key and r['rule']=='median'])
    for r in per:
        parent=r['parent'];name=r['window']
        if name.endswith('_events'):
            more=event_stats([a for a in relevant if a['parent']==parent and a['rule']==name[:-7]])
            switches=more.pop('switches');more.pop('censor_reasons')
            r.update(more)
            for base,v in switches.items():
                for target,stats in v.items():
                    r.update({base+'_'+target+'_'+k:z for k,z in stats.items()})
        else:
            switches=window_switches([a for a in windows if a['window']==name and a['parent']==parent])
            for tag,u in switches.items():r.update({tag+'_'+k:z for k,z in u.items()})
    for r in summary['events'].values():
        if split=='stress':
            require((r['events'],r['positive'],r['censored'],r['observed_no_event'])==(153,150,3,0),
                    'R2 administrative censoring changed')
    summary.update(valid_ticks=summary['windows']['all']['four_total'],
        absent_event_slots=2*summary['branches']-summary['events']['median']['events'])
    return summary,per

def run(cache,dest,net,method,seed,device,history,checkpoint=None):
    cache=Path(cache);dest=Path(dest);stamp=time.monotonic()
    require(dest.is_dir() and not (dest/'scores.json').exists(),'result path unavailable or already scored')
    manifest=sha(cache/'manifest.json')
    require((net is None)==(method in BASES),'model binding')
    pts=[];ev=[];per=[];branches=[];seen=set();keys=hashlib.sha256()
    for m,z in cache_rows(cache,set(SPLITS)):
        key=(m['split'],m['parent'],m['branch'])
        require(key not in seen,'duplicate branch');seen.add(key)
        keys.update(json.dumps([*key,m['clock'],FIRST,m['n']],separators=(',',':')).encode())
        if net is None:
            pred=ref_prediction(z,method)
            pred[:FIRST]=np.nan
        else:pred=predict(net,z['x'],z['pd'],history,device)
        p,e,b=per_branch(m,z,pred,method,seed)
        pts.extend(p);ev.extend(e);branches.append(b)
    if method in BASES:regression_check(pts,ev,method)
    out=dict(version='go2-transformer-readout-v1',method=method,seed=seed,history=history,first_tick=FIRST,
        batch_limit=BATCH,manifest=manifest,roster_sha256=keys.hexdigest(),scorer_sha=sha(__file__),
        precision='float32',new_physics=0,updates=0,stress_role='R2 development stress only',
        label_clock='Decision k: x[k-H:k], pd[k]; force target y[k]; 201 physical samples [10*k-201,10*k).',
        event_rule='21 causal high samples at 500 Hz, after known lift, before next same-pair swing. Censor insufficient follow-up. No lift means no event.',
        switch_rule='Net correct decisions vs pd1/pd9 on the same roster. Physical event hit requires within10, ID-bound truth by k and both sustained[k]. Offline only.')
    if checkpoint is not None:out['weight_sha']=sha(checkpoint)
    for split in SPLITS:
        out[split],p=split_report(pts,ev,split);per.extend(p)
    require(sha(cache/'manifest.json')==manifest,'manifest changed during readout')
    out['tables']={}
    for name,records in [('windows',pts),('events',ev),('parents',per),('branches',branches)]:
        file=dest/(name+'.csv');table(file,records);out['tables'][file.name]=sha(file)
    out['seconds']=time.monotonic()-stamp
    out=json.loads(json.dumps(out,allow_nan=False,default=native))
    save(dest/'scores.json',out)
    return out

def evaluate(cache,dest,net,method,seed,device):
    """Score one final eval-mode Transformer. Validation and R2 are never mixed."""
    from force_transformer import HISTORY
    require(method in HISTORY,'unknown Transformer method')
    return run(cache,dest,net,method,seed,device,HISTORY[method])
