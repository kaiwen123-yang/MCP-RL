"""Frozen R2 trace, one-gate and two-gate sensitivity. No controller or state update.
Use the D57 interpreter from the frozen P04 preparation. No ground-truth
fields are part of the networks; every non-replaced contact check is oracle.
"""
from pathlib import Path
import os,sys,json,hashlib,collections
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
base=Path('/root/autodl-tmp')
jobs=base/'MCP-RL-w61-joint/work/w61/pool/jobs'
def read(f):return json.loads(f.read_bytes())
def get(tag):
    k='P04-dev-force-'+tag
    lease=read(jobs/(k+'.json'))
    assert lease['state']=='ended' and lease['exit_code']==0
    return Path(lease['runtime'])/'work/p04'/k
prep=get('prepare')
sys.path.insert(0,str(prep.parents[2]/'scripts/p04/force'))
from force_data import cache_rows,sha, FIRST
from force_score import BASES,ref_prediction
from force_model import load_network,predict,deterministic,METHODS,SEEDS
deterministic(9813,'cpu')
cache=prep/'cache'; h=sha(cache/'manifest.json')
nets={};weights={}
for s in SEEDS:
 for method in METHODS:
    tag=f'{method}-{s}'
    if not (jobs/f'P04-dev-force-{tag}.json').exists() or read(jobs/f'P04-dev-force-{tag}.json')['state']!='ended':continue
    p=get(tag)/tag
    net,w=load_network(p/'weights.pt','cpu')
    assert w['manifest']==h and w['seed']==s and w['method']==method
    assert sha(p/'weights.pt')==read(p/'complete.json')['checkpoint']
    weights[tag]=read(p/'complete.json')['checkpoint'];nets[tag]=net
def first(z):return int(np.flatnonzero(z)[0]) if z.any() else None
def stats(x):return np.percentile(x,[5,50,95]).round(4).tolist() if len(x) else []
cases=[];n_total=0;err_ref=0
for m,z in cache_rows(cache,{'stress'}):
    p=Path(m['source']);n=m['n'];b=m['release'];lim=m['threshold']
    assert sha(p/'signals.npz')==m['clock']
    with np.load(p/'signals.npz') as sig:
        g=sig['gate'][:n];tr=sig['trace'][:n];F=sig['measured'][:n]
    assert np.array_equal(np.rint(500*g[:,0]),tr[:,0]) and len(g)==n
    cfg=read(base/f"MCP-RL-w59/results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59/episodes/w59-b3-{m['case'].lower()}-original-e30-a01-resolved.json")['r12_configuration']['w54_f']['contact_events']
    assert cfg['handover_measured_bodyweight_fraction']==.65 and cfg['load_confirm_s']==.006 and cfg['load_on_bodyweight_fraction']==.1
    threshold=.65*lim/.1
    clocks=np.arange(n);pair=g[:,1:3].astype(int)
    fs=F[clocks[:,None],pair]
    assert abs(fs.sum(1)-g[:,3]).max()<1e-6
    actual=g[:,6:].astype(bool)
    assert np.array_equal(actual[:,3],g[:,3]>=threshold)
    allowed=np.flatnonzero((clocks>=b)&actual.all(1))
    # Validate against actual native liftoff events. Truncate only the unreceived stop tick.
    r=read(p/'result.json');logged=np.array([round(e['time_s']*500)-round(tr[0,0])for e in r['contacts']if e['kind']=='liftoff_committed'])
    assert np.array_equal(allowed,logged[(logged>=b)&(logged<n)])
    n_total+=len(allowed)
    rest=actual[:,[0,1,4,5,6,7,8,9]].all(1)&(clocks>=b)
    cand=rest&actual[:,2]
    # For a replaced load test, take the CURRENT pair over all 3 rows, even if a
    # different pair was scheduled on an earlier row. Actual confirmation is retained.
    def load(F):
        m1=(F>=lim);z1=np.zeros_like(m1);z1[2:]=m1[2:]&m1[1:-1]&m1[:-2]
        return z1[clocks[:,None],pair].all(1)
    eq_load=(load(F)==actual[:,2])
    err_ref+=int(np.sum(~eq_load&rest))
    x={'parent':m['parent'],'branch':m['branch'],'route':m['route'],'steps':int(n-b),'n_lifts':len(allowed),
       'official_candidates':int(cand.sum()),'rest_candidates':int(rest.sum()),'real_pair_margin_N':stats(g[allowed,3]-threshold),
       'not_estimable_load_ticks':int(np.sum(~eq_load&rest)),'rest_rejected_by_load':int((rest&~actual[:,2]).sum()),'rest_rejected_by_sum':int((rest&~actual[:,3]).sum()),
       'first_actual_ms':int(2*(allowed[0]-b)) if len(allowed) else None,'results':{}}
    for tag in list(BASES)+list(nets):
        if tag in BASES:pred=ref_prediction(z,tag)
        else:pred=predict(nets[tag],z['x'],z['pd'],'cpu')
        pred=pred[:,:,1]
        assert np.isfinite(pred[FIRST:]).all()
        pair_sum=pred[clocks[:,None],pair].sum(1)
        single=cand&(pair_sum>=threshold)
        dual=rest&np.where(eq_load,load(pred),actual[:,2])&(pair_sum>=threshold)
        true_mask=actual.all(1)&(clocks>=b)
        vals={}
        for key,mask in [('pair65',single),('pair65_and_each3',dual)]:
            ix=first(mask!=true_mask);allow=mask&~true_mask;deny=true_mask&~mask
            ax=first(mask)
            vals[key]=dict(first_disagreement_ms=None if ix is None else (ix-b)*2,
                first_type='equal' if ix is None else ('premature' if mask[ix] else 'veto'),
                first_changed=ax!=first(true_mask),allows_on_rejected=int(allow.sum()),
                veto_native_lifts=int(deny.sum()),first_veto=bool(len(allowed) and deny[allowed[0]]))
        vals['pair_mae_on_lifts_N']=float(abs(pair_sum[allowed]-g[allowed,3]).mean()) if len(allowed) else None
        x['results'][tag]=vals
    cases.append(x)
assert len(cases)==88
assert len(nets)==12
summary={}
for tag in cases[0]['results']:
    v=[x['results'][tag]for x in cases]
    y=[x['pair_mae_on_lifts_N'] for x in v if x['pair_mae_on_lifts_N']is not None]
    summary[tag]=dict(branch_mean_force_mae_N=float(np.mean(y)))
    for rule in ('pair65','pair65_and_each3'):
        l=[k[rule]for k in v]
        summary[tag][rule]={k:sum(int(r[k])for r in l)for k in ('first_changed','first_veto','veto_native_lifts','allows_on_rejected')}
        summary[tag][rule].update(dict(collections.Counter(r['first_type'] for r in l)))
out=dict(scope='Observed R2 decisions only. One-gate replacement exact on fixed traces; two-gate is force-only sensitivity with actual confirmation; where the three-sample test itself fails to reconstruct the endogenous latch, leave latch unchanged. First disagreement is meaningful, subsequent states are not counterfactual.',manifest=h,weights=weights,denom=len(cases),lifts=n_total,candidates=sum(x['official_candidates'] for x in cases),relaxed=sum(x['rest_candidates'] for x in cases),reference_load_disagreements=err_ref,summary=summary,by_branch=cases)
print(json.dumps(out,allow_nan=False))

