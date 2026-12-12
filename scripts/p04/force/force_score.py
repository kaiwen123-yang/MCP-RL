"""Offline causal scoring only. No model or controller selection on R2."""
import collections, time
from force_data import *
BASES=('pd1','pd9','privileged_grf1')
def ref_prediction(z,method):
    if method=='pd1':f=z['pd']
    elif method=='pd9':f=z['avg']
    elif method=='privileged_grf1':f=np.vstack([np.zeros((1,4),'f'),z['y'][:-1]])
    else:raise ValueError(method)
    result=np.full((len(f),4,5),np.nan,dtype='f')
    result[FIRST:,:,1]=f[FIRST:]
    return result
def mean_valid(values):
    a=[x for x in values if x is not None]
    return float(np.mean(a)) if a else None
def ece(p,y):
    b=np.minimum(9,np.floor(10*p).astype(int))
    return float(sum(abs(float(p[b==j].sum())-float(y[b==j].sum()))for j in range(10))/p.size)
def point_metrics(y,p,held,th):
    f=p[:,:,1]
    pos=y>=th;pred=f>=th
    allpos=pos.all(1);allpred=pred.all(1)
    ae=np.abs(y-f)
    data=dict(foot_ticks=y.size,mae_N=ae.mean(),p95_N=np.percentile(ae,95),bias_N=(f-y).mean(),
        false_pos=int((pred&~pos).sum()),false_neg=int((~pred&pos).sum()),
        positive=int(pos.sum()),four_total=len(y),four_true=int(allpos.sum()),four_pred=int(allpred.sum()),
        four_fp=int((allpred&~allpos).sum()),four_fn=int((~allpred&allpos).sum()),
        predicted_all_four_full=int(allpred.all()),measured_all_four_full=int(allpos.all()))
    if np.isfinite(p[:,:,0]).all():
        lo,hi=p[:,:,0],p[:,:,2]
        coverage=(lo<=y)&(y<=hi)
        data.update(q10_q90_coverage=float(coverage.mean()),q10_q90_width_N=float((hi-lo).mean()),
           q10_exceeds_truth=float((lo>y).mean()),q90_below_truth=float((hi<y).mean()),
           contact_brier=float(np.mean((p[:,:,3]-(y>1.).astype(float))**2)),
           hold_brier=float(np.mean((p[:,:,4]-held)**2)),
           contact_ece=ece(p[:,:,3],y>1.),hold_ece=ece(p[:,:,4],held))
    return data
def timing(meta,pred,ids,rule):
    out=[];th=meta['threshold']
    for m in meta['events']:
        start=m['lift'];end=m['end']
        seg=pred[start:end,m['pair']]
        require(start>=FIRST,'insufficient observation history')
        high=seg>=th
        ix=first_run(high.all(1),21)
        detected=None if ix is None else 2*(start+ix-meta['release'])
        truth=m['truth_ms']
        err=None if (truth is None or detected is None or m['censored']) else detected-truth
        state='censored' if m['censored'] else (
            ('negative' if detected is None else 'spurious') if truth is None else
            'miss' if detected is None else 'early' if err< -10 else 'late' if err>10 else 'within10')
        out.append(dict(**ids,rule=rule,ordinal=m['ordinal'],legs='+'.join(map(str,m['pair'])),
             lift_ms=m['lift_ms'],later_touch_ms=m['last_touch_ms'],truth_ms=truth,detected_ms=detected,
             error_ms=err,state=state,before_touch=int(detected is not None and m['last_touch_ms'] is not None and detected<m['last_touch_ms'])))
    return out
def event_summary(ev):
    e=np.array([r['error_ms'] for r in ev if r['error_ms'] is not None])
    counts=collections.Counter(r['state']for r in ev)
    return dict(events=len(ev),positive=sum(counts[k]for k in ('early','late','within10','miss')),
        observed_no_event=counts['negative']+counts['spurious'],**{k:counts[k] for k in
           ('censored','spurious','negative','miss','early','late','within10')},
        matched=len(e),timing_mae_ms=np.abs(e).mean() if len(e)else None,
        timing_p95_ms=np.percentile(np.abs(e),95)if len(e)else None,
        timing_median_ms=np.median(e)if len(e)else None)
def score_branch(m,z,pred):
    n=m['n'];rel=m['release'];t=np.arange(n);full=t>=FIRST
    periods=dict(all=full,transition=full&z['transition'],quiet=full&~z['transition'],
        hold200=full&(t>=rel-100)&(t<rel),release1=full&(t>=rel)&(t<rel+500))
    ids={k:m[k] for k in ('split','parent','branch','route','case','completed','stop')}
    ids.update(available_ticks=n-FIRST,post_lift_count=min(2,len(m['events'])),
       held200_available=int(n>=rel and rel-100>=FIRST),release1_available=int(n>=rel+500))
    pts=[];ev=[]
    for win,mask in periods.items():
        if mask.any():
            stats=point_metrics(z['y'][mask],pred[mask],z['sustained'][mask],m['threshold'])
            pts.append(dict(**ids,window=win,**stats))
    ev+=timing(m,pred[:,:,1],ids,'median')
    if np.isfinite(pred[FIRST:,:,0]).all():ev+=timing(m,pred[:,:,0],ids,'lower_q10')
    return pts,ev
def agg_points(rows):
    denom=sum(r['foot_ticks']for r in rows)
    z=dict(branches=len(rows),foot_ticks=denom,mae_N=sum(float(r['mae_N'])*r['foot_ticks']for r in rows)/denom)
    for k in ('positive','false_pos','false_neg','four_total','four_true','four_pred','four_fp','four_fn'):
        z[k]=sum(r[k]for r in rows)
    for k in ('contact_brier','hold_brier','contact_ece','hold_ece','q10_q90_coverage','q10_q90_width_N'):
        if k in rows[0]:z['branch_mean_'+k]=mean_valid([r[k]for r in rows])
    return z
def summarize(points,events,split):
    q=[r for r in points if r['split']==split]
    ev=[r for r in events if r['split']==split]
    parents=sorted({r['parent']for r in q})
    require(len(parents)==(6 if split=='validation' else 11),'missing parents')
    if split=='stress':require(sum(r['window']=='all' for r in q)==88,'lost R2 branch')
    per=[];windows={};evt={}
    for w in ('all','transition','quiet','hold200','release1'):
        rows=[r for r in q if r['window']==w]
        if not rows:continue
        vals=[]
        for name in parents:
            group=[r for r in rows if r['parent']==name]
            if not group:continue
            s=agg_points(group);vals.append(s['mae_N'])
            per.append(dict(split=split,parent=name,window=w,**s))
        windows[w]=dict(parent_mae_N=mean_valid(vals),parents=len(vals),**agg_points(rows))
    for rule in sorted({r['rule']for r in ev}):
        use=[r for r in ev if r['rule']==rule];errs=[]
        for name in parents:
            rows=[r for r in use if r['parent']==name]
            s=event_summary(rows);errs.append(s['timing_mae_ms'])
            per.append(dict(split=split,parent=name,window=rule+'_events',**s))
        evt[rule]=dict(parent_mae_ms=mean_valid(errs),parents_with_matches=sum(t is not None for t in errs),
           **event_summary(use),by_ordinal={str(j):event_summary([r for r in use if r['ordinal']==j])for j in (1,2)})
    detail=[r for r in q if r['window']=='all']
    groups={}
    for branch in sorted({r['branch']for r in detail}):
        group=[r for r in detail if r['branch']==branch]
        p=[r for r in q if r['branch']==branch and r['window']=='hold200' and r['held200_available']]
        groups[branch]=dict(completed=sum(r['completed']for r in group),
            no_post_release_lift=sum(r['post_lift_count']==0 for r in group),all=agg_points(group),
            hold200=agg_points(p) if p else None,
            timing=event_summary([r for r in ev if r['branch']==branch and r['rule']=='median']))
    return dict(parents=len(parents),branches=len(detail),completed=sum(r['completed']for r in detail),
        no_post_release_lift=sum(r['post_lift_count']==0 for r in detail),
        windows=windows,events=evt,by_branch=groups),per
def regression_check(pts,ev,method):
    # Frozen PD benchmarks independently recomputed before model design.
    if method not in BASES:return
    edge=['long-edge','short-edge']
    pop=[r for r in pts if r['split']=='stress' and r['window']=='release1' and r['branch'] in edge]
    events=[r for r in ev if r['split']=='stress' and r['branch'] in edge and r['rule']=='median']
    ref={'pd1':(6.79834,34,7,3),'pd9':(9.37313,30,4,10),'privileged_grf1':(3.34877,44,0,0)}[method]
    got=event_summary(events)
    require(len(pop)==22 and len(events)==44 and abs(agg_points(pop)['mae_N']-ref[0])<.001 and
       (got['within10'],got['early'],got['late'])==ref[1:],'R2 edge regression mismatch')
def score(cache,dest,method,device,checkpoint=None):
    cache=Path(cache);dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    require(not (dest/'scores.json').exists(),'score already complete')
    manifest=sha(cache/'manifest.json')
    result=dict(version=VERSION,method=method,manifest=manifest,scorer_sha=sha(__file__),
        label_clock='500 Hz measured force and independent 5 kHz paired 40ms event',
        stress_role='R2 development stress only',new_physics=0,updates=0)
    if method not in BASES:
        from force_model import load_network,predict,deterministic
        deterministic(0,device)
        net,w=load_network(checkpoint,device)
        require(w['manifest']==manifest and w['method']==method,'checkpoint binding')
        result.update(seed=w['seed'],weight_sha=sha(checkpoint),registered_budget=w['registered_budget'],
            model_sha=w['model_sha'],sampling_sha=w['batch_sha256'])
    pts=[];ev=[];per=[];start=time.monotonic()
    for i,(m,z)in enumerate(cache_rows(cache,{'validation','stress'})):
        pred=ref_prediction(z,method)if method in BASES else predict(net,z['x'],z['pd'],device)
        p,e=score_branch(m,z,pred)
        pts.extend(p);ev.extend(e)
        if i%64==0:report(dict(stage='readout',method=method,branch=i))
    regression_check(pts,ev,method)
    for split in ('validation','stress'):
        result[split],rows=summarize(pts,ev,split)
        per.extend(rows)
    table(dest/'windows.csv',pts);table(dest/'events.csv',ev);table(dest/'parents.csv',per)
    result['seconds']=time.monotonic()-start
    result['tables']={k:sha(dest/k)for k in ('events.csv','parents.csv','windows.csv')}
    save(dest/'scores.json',result)
    report(dict(method=method,stress=result['stress']['events']['median']))
    return result
