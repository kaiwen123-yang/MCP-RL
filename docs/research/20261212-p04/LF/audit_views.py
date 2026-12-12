"""Run once. Read-only CPU audit of the exact LF held-out sensor profiles. No model weights are used."""
from pathlib import Path
import os,sys,hashlib,json,subprocess
def audit():
    import numpy as np
    import large_eval as ev
    from large_data import CACHE,corrupt,labels,raw_labels
    from force_data import cache_rows,sha
    from collections import defaultdict
    import torch
    torch.set_num_threads(1)
    counts=defaultdict(list);pairings={};data=hashlib.sha256()
    checked=0
    for split,gen in [('R2',cache_rows(CACHE,{'stress'})),('P1',ev.p1.iter_sources())]:
        for entry in gen:
            m,z=entry[:2];n=m['n'];k=n//2
            c=labels(m,z)
            if split=='R2':ids=np.arange(65,n)
            else:ids=entry[-1]
            assert ids.min()>=65 and ids.max()<n
            # Corrupt raw future force samples and test the k prefix offline.
            with np.load(Path(m['source'])/'signals.npz')as h:raw=h['raw_fz'].copy()
            raw[10*k:]=1.e4
            assert np.array_equal(c[:k+1],raw_labels(raw,n,m['threshold'])[:k+1])
            for case,r in ev.CASES:
                tag=ev.tag(case,r);x,pd,d=corrupt(m,z,case,r)
                assert np.isfinite(x).all() and np.isfinite(pd).all()
                if tag=='clean':
                    assert np.array_equal(x,z['x'])and np.array_equal(pd,z['pd'])
                else:
                    assert not np.array_equal(x,z['x']) and not np.array_equal(pd,z['pd'])
                m2=dict(m,branch=str(m['branch'])+'-rename')
                probe=dict(x=z['x'].copy(),pd=z['pd'].copy())
                probe['x'][k:]=.1
                probe['pd'][k+1:]=0
                y,p2,d2=corrupt(m2,probe,case,r)
                assert d['key']==d2['key'] and np.array_equal(y[:k],x[:k]) and np.array_equal(p2[:k+1],pd[:k+1])
                sig=ev.digest([x,pd]);lab=ev.digest([c])
                data.update((str([split,m['parent'],m['branch'],tag,sig,lab])+'\n').encode())
                key=(split,m['parent'],tag)
                spec=(d['key'],d['lag'],d['drop'],d['gyro_sigma'],d['q_sigma'],d['dq_sigma'])
                assert pairings.setdefault(key,spec)==spec
                counts[(split,tag)].append((len(ids),d['held_ticks'],d['lag'],d['max_lag']))
                checked+=1
    out=[]
    for (split,tag),rows in counts.items():
        a,b,c,d=zip(*rows)
        assert len(rows)==(88 if split=='R2' else 64)
        assert sum(a)==(217574 if split=='R2' else 7305)
        out.append(dict(split=split,domain=tag,branches=len(rows),inference_ticks=sum(a),
             held_packet_ticks_all_rows=sum(b),base_lag_ticks=[min(c),max(c)],max_observed_packet_age_ticks=max(d)))
    assert checked==1368 and len(out)==18
    # Bad sample in a sparse blind spot. Every second-ms sample is high.
    f=np.ones((680,4))*2.1
    k=65
    for gap in (0,1,10,11,19,20,199,200,201):
        g=f.copy();g[10*k-1-gap,0]=0
        cl=raw_labels(g,68,1)
        assert cl[k,0,0]==min(21,(gap+9)//10) and cl[k,0,1]==cl[k,0,0]
        assert cl[k,1,0]==cl[k,1,1]==21
    return dict(algorithm='LF65',training_windows_added=0,simulation_rollouts_added=0,model_results=False,
        eval_sha=sha(ev.__file__),observed_profiles=out,views_checked=checked,
        invariance_check='For each branch/view at k=floor(n/2), rename branch and overwrite sensors from k, targets are fixed. Compare x[:k], pd[:k+1]. Also overwrite raw 5k forces from 10k and compare all labels through k.',
        invariant_prefixes=checked,raw_target_prefixes=152,synthetic_boundaries=9,
        nominal_tick_ms=2,age_note='Additional observed packet age over the causal clean input. Maxima include repeated holds. Counts are over all rows of each source, not independent exposures.',
        checked_signal_and_label_sha=data.hexdigest())
if globals().get('ON_D57'):
    base=Path('/root/autodl-tmp/MCP-RL-p04-7f89691df43f')
    sys.path[:0]=[str(base/'scripts/p04/large')]
    print(json.dumps(audit()))
elif __name__=='__main__':
    f=Path(__file__)
    cmd="cd /root/autodl-tmp; export CUDA_VISIBLE_DEVICES='' CODEX_HOOK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 16 MCP-RL-p04-25b5b6a178ed/work/envs/d57/bin/python -B -"
    d=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=b'ON_D57=True\n'+f.read_bytes()))
    d['script_sha']=hashlib.sha256(f.read_bytes()).hexdigest()
    f.with_name('扰动核验.json').write_text(json.dumps(d,indent=1),encoding='utf8')
    print(d['invariant_prefixes'],d['raw_target_prefixes'],d['synthetic_boundaries'])
    for r in d['observed_profiles']:print(r['split'],r['domain'],r['held_packet_ticks_all_rows'],r['base_lag_ticks'],r['max_observed_packet_age_ticks'])
