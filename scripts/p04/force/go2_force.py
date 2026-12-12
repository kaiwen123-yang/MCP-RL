"""CLI for frozen R1/R2 offline estimation. Does not acquire scheduler resources."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse
from force_data import Path,VERSION,prepare,read,save,sha,require,report,table
from force_score import BASES,score
LEARNED=('now','history','residual','residual_now')
SEEDS=(7651,7652,7653)
def settings():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','fit','score','one','all','summary','check'))
    p.add_argument('--out',type=Path,required=True,help='dedicated output root')
    p.add_argument('--base',type=Path,default=Path('/root/autodl-tmp'))
    p.add_argument('--cache',type=Path,help='directory containing manifest.json, default OUT/cache')
    p.add_argument('--device',default='cpu',choices=('cpu','cuda','cuda:0'))
    p.add_argument('--seed',type=int,choices=SEEDS,default=7651)
    p.add_argument('--method',choices=BASES+LEARNED)
    return p.parse_args()
def commands():
    return [(m,None)for m in BASES]+[(m,s)for s in SEEDS for m in LEARNED]
def location(out,m,s):
    return out/(m if m in BASES else f'{m}-{s}')
def check(cache):
    m=read(cache/'manifest.json')
    require(m['version']==VERSION and m['loader_sha']==sha(Path(__file__).with_name('force_data.py')),'loader changed')
    files={}
    for r in m['rows']:files[r['cache']]=r['cache_sha']
    for name,digest in files.items():require(sha(cache/name)==digest,'cache hash '+name)
    require(len(files)==32,'incorrect cache size')
    stats={}
    for split,count in [('train',15),('validation',6),('stress',11)]:
        group=[r for r in m['rows'] if r['split']==split]
        parents={r['parent']for r in group}
        require(len(parents)==count,'incorrect split')
        if split=='stress':require(len(group)==88,'R2 count')
        stats[split]=dict(branches=len(group),parents=sorted(parents),ticks=sum(r['n']-r['cut_first']for r in group),
                          aborted=sum(not r['completed']for r in group))
    require(len(m['rows'])+len(m['R1_duplicate_clocks'])==655,'ledger size')
    report(dict(manifest=sha(cache/'manifest.json'),splits=stats,omitted_exact_R1_clocks=len(m['R1_duplicate_clocks'])))
def bind(cache,dest,method,seed):
    w=read(dest/'complete.json')
    require(w['manifest']==sha(cache/'manifest.json') and w['method']==method and w['seed']==seed
       and w['registered_budget'] and sha(dest/'weights.pt')==w['checkpoint'],'fit receipt mismatch')
    return w
def verify(cache,dest,m,s):
    r=read(dest/'scores.json')
    require(r['method']==m and r['manifest']==sha(cache/'manifest.json') and r['scorer_sha']==sha(Path(__file__).with_name('force_score.py')),'stale scores')
    require(all(sha(dest/k)==h for k,h in r['tables'].items()),'score table changed')
    if m in LEARNED:
        w=bind(cache,dest,m,s)
        require(r['weight_sha']==w['checkpoint'] and r['model_sha']==sha(Path(__file__).with_name('force_model.py')),'model changed')
    return r
def summary(cache,out):
    rows=[];index=[];seed_table={}
    for m,s in commands():
        dest=location(out,m,s)
        r=verify(cache,dest,m,s)
        if m in LEARNED:require(seed_table.setdefault(s,r['sampling_sha'])==r['sampling_sha'],'batch pairing failed')
        index.append(dict(run=dest.name,score_sha=sha(dest/'scores.json'),weight_sha=r.get('weight_sha')))
        for split in ('validation','stress'):
            q=r[split];v=q['windows']
            for rule,h in q['events'].items():
                rows.append(dict(method=m,seed=s,split=split,rule=rule,parents=q['parents'],branches=q['branches'],
                    completed=q['completed'],no_lift=q['no_post_release_lift'],
                    parent_mae_N=v['all']['parent_mae_N'],transition_parent_mae_N=v['transition']['parent_mae_N'],
                    quiet_parent_mae_N=v['quiet']['parent_mae_N'],hold_window_four_fp=v['hold200']['four_fp'],
                    hold_window_four_fn=v['hold200']['four_fn'],**{k:t for k,t in h.items() if k!='by_ordinal'}))
    table(out/'comparison.csv',rows)
    save(out/'ledger.json',dict(version=VERSION,manifest=sha(cache/'manifest.json'),scores=index,verified_pairing=seed_table,
        comparison_sha=sha(out/'comparison.csv'),scope='offline simulation estimator only; R2 development stress; no new plant or control rollout'))
    report(dict(stage='summary',runs=len(index),rows=len(rows)))
def main():
    a=settings();out=a.out.resolve()
    cache=(a.cache if a.cache is not None else out/'cache').resolve()
    if a.stage in ('all','prepare') and not (cache/'manifest.json').is_file():
        prepare(a.base,cache)
    if a.stage in ('check','prepare','all'):
        check(cache)
        if a.stage!='all':return
    if a.stage=='summary':return summary(cache,out)
    if a.stage!='all':require(a.method is not None,'--method required')
    for method,seed in (commands() if a.stage=='all' else [(a.method,a.seed)]):
        dest=location(out,method,seed)
        checkpoint=None
        if method in LEARNED:
            if a.stage in ('fit','one','all') and not (dest/'complete.json').is_file():
                from force_model import fit
                fit(cache,dest,method,seed,a.device)
            bind(cache,dest,method,seed)
            checkpoint=dest/'weights.pt'
        else:require(a.stage!='fit','analytic reference requires no training')
        if a.stage!='fit':
            if not (dest/'scores.json').is_file():
                score(cache,dest,method,a.device,checkpoint)
            verify(cache,dest,method,seed)
    if a.stage=='all':summary(cache,out)
if __name__=='__main__':main()
