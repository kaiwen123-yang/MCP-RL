"""FT 500 Hz shadow inference. Use exactly the archived 22 x 512 R2 timing windows."""
import sys
from p04.ft_frozen import (setup,finish,verify_job,read,sha,save,require,FIRST,HISTORY,
                           np,torch,PIN)
from p04 import force_timing as baseline
from force_data import cache_rows,COLUMNS
from transformer_eval import predict

COUNT,WARMUP,STAGES=baseline.COUNT,baseline.WARMUP,baseline.STAGES
RULES=dict(baseline.RULES,
    sample='Replay exact R2 ticks from P04-dev-force-timing, 22 branches, 512 measured calls and '
           '64 warmup calls for each method on each branch. Four methods rotate in order. No GPU.',
    estimator='One CPU FP32 ForceTransformer forward, including attention, input normalization and '
              'force quantile decoding. Batch one. Same host timing routine as the frozen MLP reference.',
    features='Build the 9 or 33 row rolling tensor from the trajectory. Only leg33res integrates gyro '
             'from the origin and forms the analytic force estimate in the timed call.',
    agreement='Compare identical ticks against CPU batch evaluation. Report force differences, '
              'threshold and support flips. Training receipt scores were computed separately on GPU.')


class TransformerStream(baseline.Stream):
    def __init__(self,method,threshold):
        super().__init__(method,threshold)
        self.learned=True
        self.needs_pd=(method=='leg33res')
        self.window=np.zeros((HISTORY[method],39),dtype='f')

    def initialize(self,raw,until):
        self.previous_gyro=raw[0,23:26].astype(float)
        start=2 if self.needs_pd else until-len(self.window)
        require(start>=2,'insufficient warmup history')
        for k in range(start,until):
            self.features(raw,k)


def benchmark(method,net,raw,z,start,threshold):
    begin,end=start-WARMUP,start+COUNT
    require(begin>=FIRST and end<=len(raw),'timing window outside trajectory')
    stream=TransformerStream(method,threshold)
    stream.initialize(raw,begin)
    ns=np.empty((COUNT,len(STAGES)),dtype=np.int64)
    force=np.empty((COUNT,4),dtype='f')
    flags=np.empty((COUNT,3),dtype=bool)
    for k in range(begin,end):
        elapsed,median,held=stream.step(raw,k,net)
        if k>=start:
            i=k-start
            ns[i],force[i],flags[i]=elapsed,median,held
    require(np.array_equal(ns[:,:4].sum(1),ns[:,4]),'timing decomposition')
    require(np.array_equal(stream.window,z['x'][end-1-net.history:end-1]),'observation lag')
    if stream.needs_pd:
        require(np.allclose(stream.prior,z['pd'][end-1],rtol=1.e-6,atol=1.e-5),'PD lag')
    # Each sequence carries its own history. Keep the 20 preceding readouts for 40 ms support.
    segment=slice(start-20-FIRST,end)
    reference=predict(net,z['x'][segment],z['pd'][segment],net.history,'cpu')[FIRST:,:,1]
    high=reference>=threshold
    sustained=np.lib.stride_tricks.sliding_window_view(high,21,axis=0).all(2)
    target=np.column_stack((sustained[:,0]&sustained[:,3],sustained[:,1]&sustained[:,2],sustained.all(1)))
    delta=abs(force-reference[20:])
    require(np.isfinite(delta).all() and delta.shape==(COUNT,4),'inference shape or finite values')
    diff=dict(max_abs_N=float(delta.max()),mean_abs_N=float(delta.mean()),
              above_1mN=int((delta>.001).sum()),different_load_labels=int(((force>=threshold)!=high[20:]).sum()),
              different_support_flags=int((flags!=target).sum()))
    return ns,diff


@torch.inference_mode()
def run(seed):
    out,cache,nets,meta=setup('timing',seed,__file__)
    old=verify_job('timing','summary.json')
    source=read(old/'summary.json')
    require(source['manifest']==PIN and source['ok'] and len(source['branches'])==22 and
            source['stages']==list(STAGES) and COUNT==512 and WARMUP==64 and
            source['driver_sha']==sha(baseline.__file__),'historical benchmark changed')
    roster={(r['parent'],r['branch']):r for r in source['branches']}
    require(len(roster)==22 and len({p for p,b in roster})==11,'historical roster')
    meta.update(rules=RULES,baseline_sha=sha(old/'summary.json'),stages=list(STAGES),
                batch=1,warmup=WARMUP,ticks_per_branch=COUNT)
    save(out/'issued.json',meta)
    durations={k:[] for k in nets}
    differences={k:[] for k in nets}
    branches=[]
    for m,z in cache_rows(cache,{'stress'}):
        key=m['parent'],m['branch']
        if key not in roster:
            continue
        rec=roster.pop(key)
        path=baseline.Path(m['source'])/'trajectory.npz'
        require(all(m[a]==rec[a] for a in ('n','release','trajectory','threshold')) and
                sha(path)==rec['trajectory'],'R2 sample binding')
        with np.load(path,allow_pickle=False) as data:
            require(str(data['fields'])==COLUMNS,'trajectory layout')
            raw=data['control']
        offset=(len(branches)+seed-7651)%4
        order=list(nets)[offset:]+list(nets)[:offset]
        for method in order:
            ns,diff=benchmark(method,nets[method],raw,z,rec['first_tick'],rec['threshold'])
            durations[method].append(ns)
            differences[method].append(diff)
        branches.append(dict(rec,order=order))
        print(seed,key,len(branches),flush=True)
    require(not roster and len(branches)==22,'missing R2 input')
    results={}
    for method,samples in durations.items():
        a=durations[method]=np.stack(samples)
        d=differences[method]
        require(a.shape==(22,512,5),'timing denominator')
        results[method]=dict(stages={k:baseline.stats(a[:,:,i]) for i,k in enumerate(STAGES)},
              max_abs_N=max(v['max_abs_N'] for v in d),above_1mN=sum(v['above_1mN'] for v in d),
              load_disagreement=sum(v['different_load_labels'] for v in d),
              support_disagreement=sum(v['different_support_flags'] for v in d),
              foot_ticks=len(d)*COUNT*4,support_flags=len(d)*COUNT*3)
    with (out/'timing_ns.npz').open('xb') as f:
        np.savez_compressed(f,**durations)
    finish(out,meta,branches=branches,methods=results,agreement_by_branch=differences,
           ticks_per_method=22*COUNT,samples_sha=sha(out/'timing_ns.npz'))


if __name__=='__main__':
    run(int(sys.argv[1]))
