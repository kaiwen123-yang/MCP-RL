"""Independent diagnostic. Decimate *true* simulated forces, never substitute them into a deployed policy."""
import subprocess,json,hashlib,os,sys,collections
from pathlib import Path
def calc():
    import numpy as np, csv
    from force_data import cache_rows,sha
    from medium_p1 import iter_sources
    cache=Path('/root/autodl-tmp/MCP-RL-p04-e6b0bda33554/work/p04/P04-dev-force-prepare/cache')
    output=dict(sources={},p1={},cuts=[.10,.20],grid_ms=2,new_train_steps=0,new_physics=0)
    def run_lengths(a):
        i=np.arange(len(a))[:,None]
        return i-np.maximum.accumulate(np.where(a,-1,i),axis=0)
    for split in ('train','validation','stress'):
        bins=np.zeros((22,22),int)
        comp=np.zeros((2,6),int)
        n=0
        for m,z in cache_rows(cache,{split}):
            cut=65 if split!='train' else max(m['cut_first'],65)
            if cut>=m['n']:continue
            file=Path(m['source'])/'signals.npz'
            assert sha(file)==m['clock']
            with np.load(file) as f:raw=f['raw_fz']
            k=np.arange(cut,m['n']);end=k*10-1
            a=np.minimum(raw[:,[0,1]],raw[:,[3,2]])
            classes=[]
            for c in (0,1):
                th=(1+c)*m['threshold']
                run=run_lengths(a>=th)[end]
                cls=np.minimum(21,(run+9)//10)
                classes.append(cls)
                dense=run>=201
                sparse=run_lengths(a[9::10]>=th)[k-1]>=21
                instant=a[end]>=th
                assert not (dense&~sparse).any()
                comp[c]+=np.array([dense.size,dense.sum(),sparse.sum(),(sparse&~dense).sum(),instant.sum(),(instant&~dense).sum()])
                if c==0:assert np.array_equal(dense,z['sustained'][k][:,[0,1]]*z['sustained'][k][:,[3,2]])
            assert (classes[0]>=classes[1]).all()
            np.add.at(bins,(classes[0].ravel(),classes[1].ravel()),1)
            n+=len(k)
        output['sources'][split]=dict(endpoints=n,distinct_categories=int((bins>0).sum()),counts=comp.tolist(),unequal=int(np.tril(bins,-1).sum()),joint_counts=bins.tolist())
    trials=[]
    for m,z,truth,gate,ids in iter_sources():
        file=Path(m['source'])/'signals.npz'
        with np.load(file) as f:raw=f['raw_fz']
        for r in truth:
            if not r['probe'].startswith('hard_'):continue
            k=r['k'];legs=list(map(int,r['pair'].split('+')))
            w=raw[10*k-201:10*k,legs].min(1);th=m['threshold']
            assert (w.min()>=th)==r['label']
            missed=np.flatnonzero(w<th)
            pad=np.diff(np.r_[0,(w<th).astype(int),0])
            runs=np.flatnonzero(pad==-1)-np.flatnonzero(pad==1)
            trials.append(dict(threshold_N=th,depth_N=round(float(th-w.min()),6),
                longest=int(max(runs,default=0)),misses_below_95pct_cut=int(np.sum(w<.95*th)),
                misses_below_90pct_cut=int(np.sum(w<.90*th)),series=[round(float(v),5)for v in w],parent=m['parent'],branch=m['branch'],k=k,label=r['label'],pair=r['pair'],
                dense_min_N=round(float(w.min()),5),sampled_min_N=round(float(w[::10].min()),5),
                endpoint21_ok=bool((w[::10]>=th).all()),lag21_ok=bool((raw[10*k-211:10*k-10:10,:][:,legs]>=th).all()),
                missed_samples=len(missed),last_miss_ms=None if not len(missed) else (200-int(missed[-1]))*.2,
                masked_instant=bool(w[-1]>=th),hash=r['window_sha']))
    for label in (True,False):
        block=[t for t in trials if t['label']==label]
        output['p1'][str(label)]=dict(n=len(block),hashes=len(set(r['hash'] for r in block)),instant=sum(r['masked_instant']for r in block),
            sampled=sum(r['endpoint21_ok']for r in block),lagged=sum(r['lag21_ok']for r in block),
            missed_quantiles=np.percentile([t['missed_samples']for t in block],[0,25,50,75,100]).tolist(),
            only_hidden_quantiles=np.percentile([t['missed_samples']for t in block if t['endpoint21_ok']],[0,25,50,75,100]).tolist())
    neg=[x for x in trials if not x['label']]
    for k,block in [('all',neg),('hidden',[t for t in neg if t['endpoint21_ok']]),('visible',[t for t in neg if not t['endpoint21_ok']])]:
        output[k]=dict(n=len(block),n_parents=len(set(x['parent']for x in block)),single=sum(x['longest']==1 for x in block),
             run_ge_5=sum(x['longest']>=5 for x in block),depth_N=np.percentile([x['depth_N'] for x in block],[0,25,50,75,100]).tolist(),
             still_fails_at95=sum(x['misses_below_95pct_cut']>0 for x in block),
             still_fails_at90=sum(x['misses_below_90pct_cut']>0 for x in block))
    return output,trials
if globals().get('ON_D57'):
    base=Path('/root/autodl-tmp/MCP-RL-p04-25b5b6a178ed')
    sys.path[:0]=[str(base/'scripts/p04'/k)for k in ('medium','force','transformers')]+[str(base/'scripts')]
    print(json.dumps(calc()))
elif __name__=='__main__':
    import csv
    f=Path(__file__);cmd="cd /root/autodl-tmp; export CUDA_VISIBLE_DEVICES='' CODEX_HOOK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 16 MCP-RL-p04-25b5b6a178ed/work/envs/d57/bin/python -B -"
    d,t=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=b'ON_D57=True\n'+f.read_bytes()))
    d['script_sha']=hashlib.sha256(f.read_bytes()).hexdigest()
    d['columns']=['total_diagonal_ticks','true_5k','sample_500','sample_500_false','instant','instant_false']
    f.with_name('采样盲区.json').write_text(json.dumps(d,indent=1),encoding='utf8')
    series={r['hash']:r.pop('series')for r in t}
    f.with_name('原始窗口曲线.json').write_text(json.dumps(series,separators=(',',':')),encoding='utf8')
    with f.with_name('困难窗口.csv').open('w',newline='',encoding='utf-8-sig')as g:
        w=csv.DictWriter(g,fieldnames=list(t[0]));w.writeheader();w.writerows(t)
    for k,a in d['sources'].items():print(k,{i:v for i,v in a.items()if i!='joint_counts'})
    print(d['all'],d['hidden'],d['visible'])
