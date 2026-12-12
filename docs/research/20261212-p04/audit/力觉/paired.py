"""CPU, read-only. P04 estimator audit from verified per-run tables. Never loads weights."""
from pathlib import Path
import hashlib,json, csv,collections,itertools,os
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
root=Path('/root/autodl-tmp/MCP-RL-p04-e6b0bda33554/work/p04')
cache=root/'P04-dev-force-prepare/cache'
seeds=(7651,7652,7653)
nets=('now','history','residual_now','residual')
bases=('pd1','pd9','privileged_grf1')
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cast(x):
    if isinstance(x,(np.integer,np.bool_,np.floating)):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x))
def mean(x):
    a=[v for v in x if v is not None]
    return float(np.mean(a)) if a else None
def getcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def key(r):return r['parent'],r['branch']
def subset(d,k):return [x for x in d if x['split']==k]
def wavg(rows,k):
    r=[a for a in rows if a.get(k)]
    # windows.csv serializes the source float32 MAE in shortest round-trip form.
    return sum(float(np.float32(t[k]) if k=='mae_N' else t[k])*int(t['foot_ticks']) for t in r)/sum(int(t['foot_ticks'])for t in r) if r else None
def summarize_points(rows):
    ns={k:sum(int(r[k])for r in rows)for k in ('foot_ticks','positive','false_pos','false_neg','four_total','four_true','four_fp','four_fn')}
    for k in ('mae_N','bias_N','q10_q90_coverage','q10_q90_width_N','q10_exceeds_truth','q90_below_truth','contact_brier','hold_brier','contact_ece','hold_ece'):
        if rows[0].get(k):ns[k]=wavg(rows,k)
    for k,a,b in [('fpr','false_pos','positive'),('four_fpr','four_fp','four_true')]:
        den=ns['foot_ticks' if k=='fpr'else'four_total']-ns[b]
        ns[k]=ns[a]/den if den else None
    ns['fnr']=ns['false_neg']/ns['positive']if ns['positive'] else None
    ns['four_fnr']=ns['four_fn']/ns['four_true'] if ns['four_true'] else None
    return ns
def state(e):
    if e['state']=='censored':return 'censored'
    if not e['truth_ms']:return 'spurious' if e['detected_ms'] else 'negative'
    if not e['detected_ms']:return 'miss'
    err=float(e['detected_ms'])-float(e['truth_ms'])
    assert abs(err-float(e['error_ms']))<1e-8
    return 'early' if err< -10 else 'late' if err>10 else 'within10'
def evstats(rows):
    counts=collections.Counter(e['state']for e in rows)
    errors=np.array([float(e['error_ms'])for e in rows if e['error_ms']])
    n=len(errors)+counts['miss']
    # Necessary, not sufficient. Even uninterrupted support starting at later touchdown
    # needs a full 40 ms. Do not compare pre-touch bounds for censored records.
    lead=np.array([float(e['later_touch_ms'])+40-float(e['detected_ms']) for e in rows
                    if e['error_ms'] and e['later_touch_ms']])
    return dict(events=len(rows),positive=n,**{k:counts[k]for k in ('negative','spurious','censored','miss','early','late','within10')},
        abs_ms=mean(abs(errors)),p95_ms=float(np.percentile(abs(errors),95)) if len(errors) else None,
        signed_ms=mean(errors),early_fraction=counts['early']/n if n else None,
        within_fraction=counts['within10']/n if n else None,
        before_earliest_by_gt2ms=int((lead>2.000001).sum()),before_earliest_by_gt10ms=int((lead>10.000001).sum()))
def aggregate(rows):
    return {k:mean([r.get(k) for r in rows]) for k in rows[0]}
manifest=read(cache/'manifest.json');manifest_sha=sha(cache/'manifest.json')
r2=[r for r in manifest['rows']if r['split']=='stress']
assert len(r2)==88
groups=collections.defaultdict(list);dedup=set();negative=[];unique_events=set()
event_hashes=collections.defaultdict(list)
for file in sorted({r['cache']for r in r2}):
    group=[r for r in r2 if r['cache']==file]
    assert sha(cache/file)==group[0]['cache_sha']
    with np.load(cache/file)as z:x,y,s=z['x'],z['y'],z['sustained']
    for r in sorted(group,key=lambda v:v['branch']):
        ix=slice(r['offset'],r['offset']+r['n'])
        h=hashlib.sha256(x[ix].tobytes()+y[ix].tobytes()+s[ix].tobytes()).hexdigest()
        if not groups[h]:dedup.add(key(r))
        groups[h].append(key(r))
        for event in r['events']:
            if event['truth_ms'] is None or event['censored']:continue
            end=min(r['n'],r['release']+int(np.ceil(event['truth_ms']/2))+1)
            # Exact equality through the physical confirmation. Require same identity within parent.
            kval=key(r)+(str(event['ordinal']),)
            sig=(r['parent'],event['ordinal'],event['lift_ms'],event['truth_ms'],
                 hashlib.sha256(x[ix][:end].tobytes()+y[ix][:end].tobytes()).hexdigest())
            if not event_hashes[sig]:unique_events.add(kval)
            event_hashes[sig].append(kval)
for r in manifest['rows']:
    if r['split']=='train':continue
    for e in r['events']:
        if e['truth_ms'] is not None and not e['censored']:continue
        q=dict(parent=r['parent'],branch=r['branch'],stop=r['stop'],ordinal=e['ordinal'],pair=e['pair'],
               lift_ms=e['lift_ms'],last_touch_ms=e['last_touch_ms'],follow_ms=(e['end']-e['lift'])*2,censored=e['censored'])
        p=Path(r['source'])/'signals.npz'
        if p.exists():
            assert sha(p)==r['clock']
            with np.load(p)as z:f=z['raw_fz'][e['lift']*10:e['end']*10,e['pair']]
            b=(f>=r['threshold']).all(1)
            marker=np.diff(np.r_[0,b,0])
            count=int((np.flatnonzero(marker==-1)-np.flatnonzero(marker==1)).max(initial=0))
            q.update(max_pair_span_ms=max(0,count-1)*.2,raw_samples=len(f))
        negative.append(q)
identities={};pairs=[];branchout=[];pointout=[];parents_table=[];evout=[];checks={};traces={}
def ident(method,seed):return method if method in bases else f'{method}-{seed}'
tags=[(m,None) for m in bases]+[(m,s)for m in nets for s in seeds]
for method,seed in tags:
    tag=ident(method,seed);d=root/('P04-dev-force-'+tag)/tag
    sc=read(d/'scores.json');receipt=read(d.parent/'receipt.json')
    assert sha(d/'scores.json')==receipt['sha256'] and sc['manifest']==manifest_sha
    assert all(sha(d/f)==ref for f,ref in sc['tables'].items())
    if seed:
        assert checks.setdefault(seed,sc['sampling_sha'])==sc['sampling_sha']
        assert sha(d/'weights.pt')==sc['weight_sha'] and sc['registered_budget']
    wins,ev,pr=[getcsv(d/f)for f in ('windows.csv','events.csv','parents.csv')]
    assert all(state(e)==e['state']for e in ev)
    identities[tag]=dict(score_sha=receipt['sha256'],tables=sc['tables'],weight=sc.get('weight_sha'),n=[len(wins),len(ev),len(pr)])
    for split in ('stress','validation'):
        w=subset(wins,split);e=subset(ev,split);p=subset(pr,split)
        byname={key(q):q for q in w if q['window']=='all'}
        assert len(byname)==(88 if split=='stress' else 110)
        parents=sorted(set(q['parent']for q in w))
        for rule in sorted({q['rule']for q in e}):
            events=[q for q in e if q['rule']==rule]
            eventkeys={(q['parent'],q['branch'],q['ordinal']):(q['lift_ms'],q['truth_ms'],q['later_touch_ms'],q['legs'])for q in events}
            assert checks.setdefault(split,eventkeys)==eventkeys and len(events)==len(eventkeys)
            traces[split,tag,rule]={(q['parent'],q['branch'],q['ordinal']):q for q in events}
            for role,selector in [('all',lambda r:True),('first',lambda r:r['ordinal']=='1'),('second',lambda r:r['ordinal']=='2'),
                    ('dedup',lambda r:key(r) in dedup),('without_oracle',lambda r:'oracle' not in r['branch'])]:
                if split=='validation' and role in ['dedup','without_oracle']:continue
                sel=[q for q in events if selector(q)]
                totals=evstats(sel)
                parentmean=aggregate([evstats([q for q in sel if q['parent']==pa])for pa in parents])
                evout.append(dict(run=tag,split=split,rule=rule,group=role,**totals,parent_mae_ms=parentmean['abs_ms'],
                                   parent_early_rate=parentmean['early_fraction'],parent_within_rate=parentmean['within_fraction']))
                if role=='all':
                    h=sc[split]['events'][rule]
                    for k in ('early','late','miss','censored','within10','spurious','negative'):
                        assert totals[k]==h[k]
                    assert abs(parentmean['abs_ms']-h['parent_mae_ms'])<1.e-8
        for window in ('all','transition','quiet','hold200','release1'):
            ww=[q for q in w if q['window']==window]
            rv=[]
            for parent in parents:
                group=[r for r in ww if r['parent']==parent]
                per=summarize_points(group);rv.append(per)
                ref,=[r for r in p if r['parent']==parent and r['window']==window]
                assert abs(per['mae_N']-float(ref['mae_N']))<1.e-8
                for k in ('foot_ticks','positive','false_pos','false_neg','four_total','four_true','four_fp','four_fn'):
                    assert per[k]==int(ref[k])
                if window=='all':
                    for rule in sorted({x['rule'] for x in e}):
                        src=[q for q in e if q['rule']==rule and q['parent']==parent]
                        st=evstats(src)
                        ref,=[r for r in p if r['parent']==parent and r['window']==rule+'_events']
                        for k in ('early','late','within10','negative','spurious','miss','censored'):assert st[k]==int(ref[k])
                        if st['abs_ms'] is not None:assert abs(float(ref['timing_mae_ms'])-st['abs_ms'])<1e-8
                        parents_table.append(dict(run=tag,split=split,parent=parent,row=rule+'_events',**st))
                parents_table.append(dict(run=tag,split=split,parent=parent,row=window,**per))
            item=aggregate(rv)
            assert abs(item['mae_N']-sc[split]['windows'][window]['parent_mae_N'])<1e-8
            pointout.append(dict(run=tag,split=split,window=window,**item))
        if split=='stress':
            for br in sorted({r['branch']for r in w}):
                ss=[q for q in e if q['rule']=='median' and q['branch']==br]
                hh=[q for q in w if q['branch']==br and q['window']=='hold200' and q['held200_available']=='1']
                tt=[q for q in w if q['branch']==br and q['window']=='transition']
                branchout.append(dict(run=tag,branch=br,**evstats(ss),no_lift=sum(int(r['post_lift_count'])==0 for r in byname.values()if r['branch']==br),
                       transition_mae_N=mean([float(q['mae_N']) for q in tt]),
                       hold_four_fp=sum(int(q['four_fp']) for q in hh),hold_four_fn=sum(int(q['four_fn']) for q in hh),
                       hold_four_true=sum(int(q['four_true'])for q in hh),hold_total=sum(int(q['four_total'])for q in hh)))
            for role,selector in [('unique_to_confirm',lambda k:k in unique_events),
                                  ('edge_guard_only',lambda k:k[1].endswith(('-edge','-guard')))]:
                sel=[q for q in e if q['rule']=='median' and selector(key(q)+(q['ordinal'],))]
                parentmean=aggregate([evstats([q for q in sel if q['parent']==pa])for pa in parents])
                evout.append(dict(run=tag,split=split,rule='median',group=role,**evstats(sel),parent_mae_ms=parentmean['abs_ms'],
                                   parent_early_rate=parentmean['early_fraction'],parent_within_rate=parentmean['within_fraction']))
def contrast_stats(A):
    # A is seeds x parents. Each bootstrap draw samples parent columns once across ALL methods and seeds.
    # Also report crossed seed x parent resampling and leave-one-parent sensitivity.
    s,p=A.shape;random=np.random.default_rng(33718)
    ix=random.integers(0,p,size=(12000,p))
    si=random.integers(0,s,size=(12000,s))
    stable=A.mean(0)
    parentboot=stable[ix].mean(1)
    cross=A[si[:,:,None],ix[:,None,:]].mean((1,2))
    loo=(stable.sum()-stable)/(p-1)
    return dict(delta=A.mean(),seed_delta=A.mean(1),parent_interval=np.quantile(parentboot,[.025,.975]),
                crossed_interval=np.quantile(cross,[.025,.975]),loo_min=loo.min(),loo_max=loo.max(),
                negative_parents=int((stable< -1.e-10).sum()),positive_parents=int((stable>1.e-10).sum()),
                by_parent=stable)
stats={};byindex={(r['split'],r['row'],r['parent'],r['run']):r for r in parents_table}
for split in ('validation','stress'):
    parents=sorted({r['parent']for r in parents_table if r['split']==split})
    for window,measure in [('all','mae_N'),('transition','mae_N'),('quiet','mae_N'),('transition','fpr'),('transition','fnr'),
                       ('transition','hold_brier'),('transition','q10_q90_coverage'),('median_events','abs_ms'),
                       ('median_events','early_fraction'),('median_events','within_fraction')]:
        mat={m:np.array([[byindex[split,window,p,ident(m,s)][measure]for p in parents]for s in seeds],dtype=float)
             for m in nets+bases if measure in byindex[split,window,parents[0],ident(m,seeds[0])]}
        raw=mat['history']-mat['now'];mixed=mat['residual']-mat['residual_now']
        differences={'history-now':raw,'residual-residual_now':mixed,'residual-history':mat['residual']-mat['history'],
            'residual_now-now':mat['residual_now']-mat['now'],'history_main':(raw+mixed)/2,'physical_main':(mat['residual']-mat['history']+mat['residual_now']-mat['now'])/2,
            'interaction':mixed-raw}
        if 'pd1' in mat:
            differences.update({'history-pd1':mat['history']-mat['pd1'],'residual-pd1':mat['residual']-mat['pd1']})
        for label,grid in differences.items():
            if np.isfinite(grid).all():stats[split+'/'+window+'/'+measure+'/'+label]=contrast_stats(grid)
def event_pairs(split,m1,m0,rule1='median',rule0='median',drop_repeats=False):
    out=[];counts=collections.Counter();identical=collections.Counter()
    for seed in seeds:
        a=traces[split,ident(m1,seed),rule1];b=traces[split,ident(m0,seed),rule0]
        n=0;gain=0;lost=0;early_gain=0;early_lost=0;better=[];timedelta=[]
        for k in a:
            if drop_repeats and k[:2] not in dedup:continue
            if not a[k]['truth_ms'] or a[k]['state']=='censored':continue
            n+=1
            u,v=a[k]['state'],b[k]['state']
            gain+=int(u=='within10' and v!='within10');lost+=int(v=='within10' and u!='within10')
            early_gain+=int(u!='early'and v=='early');early_lost+=int(u=='early'and v!='early')
            if a[k]['error_ms'] and b[k]['error_ms']:
                delta=abs(float(a[k]['error_ms']))-abs(float(b[k]['error_ms']))
                better.append(delta);timedelta.append(float(a[k]['detected_ms'])-float(b[k]['detected_ms']))
            if u=='within10' and v!='within10':counts[k]+=1
            if u!='within10' and v=='within10':counts[k]-=1
            if a[k]['detected_ms']==b[k]['detected_ms']:identical[k]+=1
        out.append(dict(seed=seed,n=n,gain=gain,lost=lost,early_fixed=early_gain,early_new=early_lost,
                     same_ms=int((np.array(timedelta)==0).sum()),better_abs=int((np.array(better)<-1.e-9).sum()),
                     worse_abs=int((np.array(better)>1.e-9).sum()),delta_abs_ms=mean(better)))
    return dict(rows=out,three_gain=[k for k,v in counts.items()if v==3],three_lost=[k for k,v in counts.items() if v==-3],
                three_identical=sum(v==3 for v in identical.values()))
for split in ('stress','validation'):
    for left,right in [('history','now'),('residual','residual_now'),('residual','history'),('residual_now','now'),('history','pd1'),('residual','pd1')]:
        pairs.append(dict(dataset=split,comparison=left+'-'+right,**event_pairs(split,left,right)))
    for left in nets:
        pairs.append(dict(dataset=split,comparison=left+'-q10-vs-p50',**event_pairs(split,left,left,'lower_q10')))
problems=[]
for item in negative:
    k=(item['parent'],item['branch'],str(item['ordinal']))
    ss='stress' if item['parent'].startswith('R2') else 'validation'
    problems.append(dict(**item,flags={tag+'_'+rule:c[k]['detected_ms'] for (part,tag,rule),c in traces.items()if part==ss and c[k]['detected_ms']}))
raw_diag=collections.defaultdict(list)
for m in r2:
    path=Path(m['source'])/'signals.npz'
    assert sha(path)==m['clock']
    with np.load(path)as z:f=z['raw_fz']
    for j in m['events']:
        if j['truth_ms'] is None or j['censored']:continue
        k=key(m)+(str(j['ordinal']),)
        # Actual 5 kHz force in the 40 ms leading up to the declared event,
        # independent of the network output. Exclude the next action.
        for (split,tag,rule),events in traces.items():
            if split!='stress':continue
            record=events[k]
            if not record['detected_ms']:continue
            end=m['release']*10+round(float(record['detected_ms'])*5)
            force=f[end-201:end,j['pair']].min(1)
            assert len(force)==201
            low=force<m['threshold']
            severe=record['state']=='early'
            premature=float(record['error_ms'])< -1.e-6
            if severe:assert low.any() or float(record['detected_ms'])<j['last_touch_ms']+40.
            raw_diag[tag,rule].append(dict(early=severe,early_missing=severe and low.any(),
              prior_to_truth=premature,prior_to_truth_gt2=float(record['error_ms'])< -2.000001,
              prior_failed40=premature and low.any(),prior_failed_within10=premature and low.any() and record['state']=='within10',
              early_below1N=severe and (force<1).any(),early_gap_lt1ms=severe and 0<low.sum()<=5,
              early_gap_ge5ms=severe and low.sum()>=25,early_gap_ticks=int(low.sum()) if severe else None,
              early_min_Fz_N=force.min() if severe else None,below1N=(force<1).any(),failed_40ms=low.any(),
              failed_despite_10ms=low.any() and record['state']=='within10'))
raw_summary=[]
for (tag,rule),rows in raw_diag.items():
    vals={k:sum(bool(q[k])for q in rows)for k in ('early','early_missing','early_below1N','early_gap_lt1ms','early_gap_ge5ms','below1N','failed_40ms','failed_despite_10ms','prior_to_truth','prior_to_truth_gt2','prior_failed40','prior_failed_within10')}
    ticks=[v['early_gap_ticks']for v in rows if v['early']]
    raw_summary.append(dict(run=tag,rule=rule,n=len(rows),median_early_missing_ticks=np.median(ticks) if ticks else None,**vals))
out=dict(manifest=manifest_sha,source=str(root),identity=identities,batch_pairs={s:checks[s]for s in seeds},duplicated=[q for q in groups.values()if len(q)>1],
    raw_dwell_5khz=raw_summary,
    duplicated_to_confirmation=[q for q in event_hashes.values() if len(q)>1],
    censored_and_unconfirmed=problems,point_parent_mean=pointout,event_totals=evout,stress_branches=branchout,paired_intervals=stats,
    event_pairs=pairs,parents=parents_table,physics_steps=0,updates=0)
print(json.dumps(out,default=cast,allow_nan=False,ensure_ascii=False,separators=(',',':')))
