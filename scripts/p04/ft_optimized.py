"""Paired batch-one FP32 CPU timing of frozen TorchScript and eager FT-7651."""
import hashlib
import os
import time
import warnings
from p04 import ft_frozen as ft
from p04 import ft_timing as old
from p04.ft_frozen import (ROOT,POOL,HISTORY,head,model,devices,sha,read,save,verify_job,
                           require,finish,now,torch,np,PIN)
from p04.ft_timing import COUNT,WARMUP,STAGES,TransformerStream,cache_rows,COLUMNS
from pathlib import Path

SEED=7651
ID='P04-dev-FTopt-7651'
PREVIOUS='P04-dev-FTtiming-7651'
MODES=('eager','frozen')
RULES=dict(old.RULES,
    estimator='Unchanged complete FP32 ForceTransformer forward, static batch one, eval mode. '
              'Compare original eager modules against torch.jit.trace and torch.jit.freeze with '
              'optimize_numerics=False. No quantization, training, tensor packing across time, '
              'past-key cache, pruning, compilation service, downloads or GPU.',
    pairing='Each method runs both modes on each complete original R2 timing window. Switch which '
            'mode goes first by branch and method. Restore gyro and history from the branch origin. '
            'Same 64 warmup and 512 timed steps per arm. No future row enters a prediction.',
    agreement='Check both modes at each tick against the same trajectory and stored causal features. '
              'Compare all 12 force quantiles, 8 logits and 8 decoded probabilities, plus instantaneous '
              '10%-body-weight decisions, 21-sample sustained decisions and support flags. '
              'Record any discrepancy separately from latency. Store per-window digests and all timings. '
              'Fields ending in _bits count FP32 scalars whose bit patterns differ.',
    timing='Single logical CPU. Host wall time from causal inputs through 21-sample support flags. '
           'Separate graph construction, warmup and validation copies from the timed interval. '
           'Telemetry copies may affect cache behavior, so compare both current arms and the '
           'original eager receipt separately. Offline only, no hardware or real-time claim.',
    exactness='Bitwise identity is reported separately from threshold and flag agreement. '
              'Optimization is called exact only if warmup and measured ticks agree, including '
              'features, quantiles, logits and probabilities. No output substitutions.')


def transform(net):
    """Synthetic trace inputs never contain evaluation data or future observations."""
    start=time.perf_counter()
    with torch.no_grad(),warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        sample=net.mean.view(1,1,39).expand(1,net.history,39).contiguous()
        prior=torch.full((1,4),30.,dtype=torch.float32)
        traced=torch.jit.trace(net.eval(),(sample,prior),check_trace=False,strict=True)
        frozen=torch.jit.freeze(traced.eval(),optimize_numerics=False)
        elapsed=time.perf_counter()-start
        probe=[]
        perturb=torch.arange(sample.numel(),dtype=torch.float32).sin().reshape_as(sample)
        for scale in (0.,.5,-1.5):
            x=sample+scale*perturb*net.scale
            pd=prior+scale*torch.tensor([[1.,2.,4.,8.]])
            eager=net(x,pd)
            graph=frozen(x,pd)
            require(all(a.shape==b.shape and a.dtype==b.dtype==torch.float32 and torch.isfinite(b).all()
                        for a,b in zip(eager,graph)), 'trace output shape')
            probe.append(dict(max_abs=max(float(abs(a-b).max()) for a,b in zip(eager,graph)),
                              exact=all(torch.equal(a,b) for a,b in zip(eager,graph))))
    digest=hashlib.sha256(str(frozen.graph).encode()).hexdigest()
    return frozen,dict(trace_and_freeze_s=elapsed,synthetic_checks=probe,
                       trace_warnings=sorted(set(str(a.message) for a in notes)),graph_sha=digest)


def one_step(stream,raw,k,net):
    """Identical timed operations to force_timing.Stream.step for a learned method."""
    clock=time.perf_counter_ns
    t0=clock()
    obs=stream.features(raw,k)
    t1=clock()
    if stream.learned:
        features=torch.from_numpy(stream.window[None])
        prior=torch.from_numpy(stream.prior[None])
    t2=clock()
    if stream.learned:
        quantiles,logits=net(features,prior)
    t3=clock()
    if stream.learned:
        result=torch.cat((quantiles,logits.sigmoid()),2).numpy()[0]
        median=result[:,1].copy()
    t4=clock()
    stream.counter[:]=(stream.counter+1)*(median>=stream.threshold)
    held=stream.counter>=21
    flags=(held[0]&held[3],held[1]&held[2],held.all())
    t5=clock()
    return (t1-t0,t3-t2,(t2-t1)+(t4-t3),t5-t4,t5-t0),result,logits.numpy()[0],held,flags


@torch.inference_mode()
def replay(method,net,raw,start,threshold):
    first=start-WARMUP
    n=COUNT+WARMUP
    require(first>=ft.FIRST and start+COUNT<=len(raw),'timing window')
    s=TransformerStream(method,threshold)
    s.initialize(raw,first)
    record=dict(x=np.empty((n,HISTORY[method],39),dtype='f'),pd=np.empty((n,4),dtype='f'),
                output=np.empty((n,4,5),dtype='f'),logits=np.empty((n,4,2),dtype='f'),
                held=np.empty((n,4),dtype=bool),flags=np.empty((n,3),dtype=bool))
    ns=np.empty((n,len(STAGES)),dtype=np.int64)
    for i in range(n):
        dt,result,logits,held,flags=one_step(s,raw,first+i,net)
        # These copies are intentionally outside t0:t5 for both modes.
        ns[i]=dt
        record['x'][i]=s.window
        record['pd'][i]=s.prior
        record['output'][i]=result
        record['logits'][i]=logits
        record['held'][i]=held
        record['flags'][i]=flags
    require(np.array_equal(ns[:,:4].sum(1),ns[:,4]) and np.all(ns>=0),'stage clocks')
    require(all(np.isfinite(a).all() for a in record.values()),'nonfinite input or result')
    return ns[WARMUP:],record


def rolling_flags(high):
    # Axis 0 is decision time. The first 20 samples have no confirmation yet.
    out=np.zeros_like(high,dtype=bool)
    out[20:]=np.lib.stride_tricks.sliding_window_view(high,21,axis=0).all(-1)
    return out


def checks(a,b,z,method,start,threshold):
    first=start-WARMUP
    k=np.arange(first,start+COUNT)
    x=z['x'][k[:,None]+np.arange(-HISTORY[method],0)]
    pd=z['pd'][k] if method=='leg33res' else np.zeros((len(k),4),dtype='f')
    audit={}
    for mode,r in zip(MODES,(a,b)):
        require(np.array_equal(r['x'],x),'trajectory history mismatch '+mode)
        require(np.allclose(r['pd'],pd,atol=1.e-5,rtol=1.e-6),'PD clock mismatch '+mode)
        high=r['output'][:,:,1]>=threshold
        held=rolling_flags(high)
        support=np.column_stack((held[:,0]&held[:,3],held[:,1]&held[:,2],held.all(1)))
        require(np.array_equal(held,r['held']) and np.array_equal(support,r['flags']),'threshold state')
        audit[mode]=dict(pd_max_abs_N=float(abs(pd-r['pd']).max()),
                         sha256={key:hashlib.sha256(v.tobytes()).hexdigest() for key,v in r.items()})
    def report(mask):
        def changes(u,v):
            return int(np.count_nonzero(u[mask]!=v[mask]))
        def bits(u,v):
            return changes(u.view(np.int32),v.view(np.int32))
        aa,bb=(r['output'] for r in (a,b))
        high_a=aa[:,:,:3]>=threshold
        high_b=bb[:,:,:3]>=threshold
        row=dict(ticks=len(k[mask]),feature_bits=bits(a['x'],b['x']),pd_bits=bits(a['pd'],b['pd']),
                 quantile_bits=bits(aa[:,:,:3],bb[:,:,:3]),probability_bits=bits(aa[:,:,3:],bb[:,:,3:]),
                 logit_bits=bits(a['logits'],b['logits']),
                 median_labels=changes(high_a[:,:,1],high_b[:,:,1]),
                 all_quantile_labels=changes(high_a,high_b),
                 all_quantile_confirmations=changes(rolling_flags(high_a),rolling_flags(high_b)),
                 median_confirmations=changes(a['held'],b['held']),support_flags=changes(a['flags'],b['flags']),
                 probability_half_labels=changes(aa[:,:,3:]>=.5,bb[:,:,3:]>=.5),
                 force_max_abs_N=float(abs(aa[mask,:,:3]-bb[mask,:,:3]).max()),
                 probability_max_abs=float(abs(aa[mask,:,3:]-bb[mask,:,3:]).max()),
                 logit_max_abs=float(abs(a['logits'][mask]-b['logits'][mask]).max()))
        return row
    audit.update(warmup=report(slice(None,WARMUP)),measured=report(slice(WARMUP,None)))
    changed=np.zeros(len(k),dtype=bool)
    for key in a:
        u,v=a[key],b[key]
        if u.dtype==np.float32:
            u,v=u.view(np.int32),v.view(np.int32)
        changed|=(u!=v).reshape(len(k),-1).any(1)
    audit['first_divergent_tick']=int(k[changed][0]) if changed.any() else None
    return audit


def summarize(timed,audits,original):
    result={}
    for method in HISTORY:
        a,b=(timed[method+'_'+key] for key in MODES)
        require(a.shape==b.shape==(22,512,5),'timing denominator')
        stages={name:{s:old.baseline.stats(ticks[:,:,j]) for j,s in enumerate(STAGES)}
                for name,ticks in [('archived_eager',original[method]),('eager',a),('frozen',b)]}
        agreement={}
        for period in ('measured','warmup'):
            rows=[v[period] for v in audits[method]]
            agreement[period]={k:(max(r[k] for r in rows) if '_max_abs' in k else sum(r[k] for r in rows))
                               for k in rows[0]}
        exact=all(r['first_divergent_tick'] is None for r in audits[method])
        decisions=all(r[k]==0 for r in agreement.values() for k in
                      ('all_quantile_labels','all_quantile_confirmations','support_flags','probability_half_labels'))
        pairs=dict(eager_only_over=int(((a[:,:,4]>2000000)&(b[:,:,4]<=2000000)).sum()),
                   frozen_only_over=int(((b[:,:,4]>2000000)&(a[:,:,4]<=2000000)).sum()),
                   both_over=int(((a[:,:,4]>2000000)&(b[:,:,4]>2000000)).sum()),
                   median_paired_saving_us=float(np.median(a[:,:,4]-b[:,:,4])/1.e3),
                   median_speed_ratio=stages['eager']['end_to_end']['median_us']/stages['frozen']['end_to_end']['median_us'])
        result[method]=dict(stages=stages,agreement=agreement,bitwise_exact=exact,
                            all_decisions_match=decisions,paired=pairs)
    return result


def run():
    require(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'W61 lease')
    machine=devices()
    rev=head()
    out=ROOT/'work/p04'/ID
    require(ROOT.name=='MCP-RL-p04-'+rev[:12] and out.with_suffix('.issued').read_text().strip()==rev,
            'frozen ticket binding')
    cache=verify_job('prepare','cache/manifest.json')/'cache'
    require(sha(cache/'manifest.json')==PIN,'cache drift')
    prior=read(POOL/'jobs'/(PREVIOUS+'.json'))
    require(prior['state']=='ended' and prior['exit_code']==0,'eager benchmark still open')
    path=Path(prior['runtime'])/'work/p04'/PREVIOUS
    receipt=read(path/'receipt.json')
    src=read(path/'summary.json')
    require(receipt['sha256']==sha(path/'summary.json') and receipt['ok'] and receipt['id']==PREVIOUS and
            src['samples_sha']==sha(path/'timing_ns.npz') and src['seed']==SEED and src['manifest']==PIN and
            src['loader_sha']==sha(ft.__file__) and src['driver_sha']==sha(old.__file__) and
            src['batch']==1 and src['warmup']==WARMUP and src['ticks_per_branch']==COUNT and
            src['ticks_per_method']==22*COUNT and src['stages']==list(STAGES),'benchmark drift')
    with np.load(path/'timing_ns.npz',allow_pickle=False) as z:
        original=dict(z)
    nets,bindings={},{}
    for method in HISTORY:
        net,binding=model(method,SEED)
        require(binding==src['models'][method],'eager checkpoint drift')
        bindings[method]=binding
        nets[method]=dict(eager=net)
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(id=ID,source=rev,seed=SEED,started=now(),offline=True,closed_loop=False,
              models=bindings,driver_sha=sha(__file__),eager_sha=receipt['sha256'],manifest=PIN,
              machine=machine,batch=1,stages=list(STAGES),new_physics=0,updates=0,rules=RULES)
    save(out/'issued.json',meta)
    prep={}
    for method in HISTORY:
        nets[method]['frozen'],prep[method]=transform(nets[method]['eager'])
    save(out/'trace.json',prep)
    durations={m+'_'+mode:[] for m in HISTORY for mode in MODES}
    audits={m:[] for m in HISTORY}
    branches=[]
    for m,z in cache_rows(cache,{'stress'}):
        if m['branch'] not in ('short-edge','long-edge'):
            continue
        index=len(branches)
        rec=src['branches'][index]
        file=Path(m['source'])/'trajectory.npz'
        require(all(m[k]==rec[k] for k in ('parent','branch','n','trajectory','release','threshold'))
                and sha(file)==rec['trajectory'],'sample ordering')
        with np.load(file,allow_pickle=False) as archive:
            require(str(archive['fields'])==COLUMNS,'trajectory layout')
            raw=archive['control']
        order={}
        for method in rec['order']:
            details={}
            order[method]=MODES if (index+list(HISTORY).index(method))%2==0 else MODES[::-1]
            for mode in order[method]:
                ns,details[mode]=replay(method,nets[method][mode],raw,rec['first_tick'],rec['threshold'])
                durations[method+'_'+mode].append(ns)
            audit=checks(details['eager'],details['frozen'],z,method,rec['first_tick'],rec['threshold'])
            audits[method].append(audit)
        branches.append(dict(rec,mode_order=order))
        print('paired',len(branches),m['parent'],m['branch'],flush=True)
    require(len(branches)==len(src['branches'])==22,'branch denominator')
    timed={key:np.stack(rows) for key,rows in durations.items()}
    methods=summarize(timed,audits,original)
    with (out/'timing_ns.npz').open('xb') as f:
        np.savez_compressed(f,**timed)
    save(out/'equivalence.json',audits)
    finish(out,meta,methods=methods,branches=branches,trace=prep,ticks_per_method=22*COUNT,
           samples_sha=sha(out/'timing_ns.npz'),all_bitwise_exact=all(r['bitwise_exact'] for r in methods.values()),
           all_decisions_match=all(r['all_decisions_match'] for r in methods.values()))


if __name__=='__main__':
    run()
