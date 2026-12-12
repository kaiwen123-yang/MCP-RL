"""Separate finite sampling, a 2 ms observation lag and the estimator's own errors.
All tests reuse the exact P1 probe roster. Available samples are strictly at or before k.
"""
import os,csv,collections,hashlib
import numpy as np
from p02x.resident import head,read,put,ROOT,POOL,FLAGS
from p02x.ladder import sha
from pathlib import Path

def join(d):
    with d.open(encoding='utf-8-sig') as fh:return list(csv.DictReader(fh))
def main():
    assert os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0'
    key='P04-dev-force-negative-r1'
    t=read(POOL/'jobs'/(key+'.json'))
    assert t['state']=='ended' and not t['exit_code']
    src=Path(t['runtime'])/'work/p04'/key
    report=read(src/'summary.json')
    assert report['status']=={'scored':64} and report['ok']
    for k in ['windows.csv','predictions.csv','branches.csv']:
        assert sha(src/k)==report['artifacts'][k]
    out=ROOT/'work/p04/P04-dev-force-clocks'
    out.mkdir(exist_ok=False)
    def identity(r):return tuple(r[k] for k in ('parent','branch','probe','pair','ordinal','k'))
    proxy={identity(r):r['predicted']=='True' for r in join(src/'predictions.csv') if r['method']=='privileged_grf1'}
    scored=[r for r in join(src/'windows.csv') if r['status']=='observed']
    assert len(scored)==len(proxy)
    samples=[]
    for m in join(src/'branches.csv'):
        label=m['parent'];name=m['branch']
        t=read(POOL/'jobs'/('P04-dev-'+label+'.json'))
        d=Path(t['runtime'])/'work/p04/P1'/('parent-'+label[-2:])/name
        assert sha(d/'signals.npz')==m['clock_sha']
        with np.load(d/'signals.npz') as z:raw=z['raw_fz'];ctrl=z['measured'].astype('f')
        for r in scored:
            if r['parent']!=label or r['branch']!=name:continue
            pair=[int(s) for s in r['pair'].split('+')]
            j=int(r['k']);limit=float(r['threshold_N'])
            a=10*j-201;b=10*j
            assert a>=10
            x=raw[a:b,pair]
            assert len(x)==201 and hashlib.sha256(x.tobytes()).hexdigest()==r['window_sha']
            actual=bool(x.min()>=limit)
            assert actual==(r['label']=='True')
            decisions={'dense_current':actual,'dense_lag':bool(raw[a-10:b-10,pair].min()>=limit),
                       'sample_current':bool(x[::10].min()>=limit),
                       'sample_lag':bool(raw[a-10:b-10:10,pair].min()>=limit),
                       'feedback_current':bool(ctrl[j-20:j+1,pair].min()>=limit),
                       'feedback_lag':bool(ctrl[j-21:j,pair].min()>=limit)}
            assert decisions['feedback_lag']==proxy[identity(r)]
            assert not actual or decisions['sample_current']
            samples.append(dict(parent=label,branch=name,kind=r['probe'],pair=r['pair'],tick=j,
                 raw_below=int((x.min(1)<limit).sum()),**decisions))
    assert len(samples)==len(scored)
    with (out/'clocks.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=samples[0]);w.writeheader();w.writerows(samples)
    summary={}
    for kind in sorted({r['kind'] for r in samples}):
        cells=[r for r in samples if r['kind']==kind]
        result=dict(n=len(cells),parents=len({r['parent'] for r in cells}),positive=sum(r['dense_current'] for r in cells))
        for method in decisions:
            result[method]=dict(fp=sum(r[method] and not r['dense_current'] for r in cells),
                       fn=sum(not r[method] and r['dense_current'] for r in cells))
        result['feedback_differs_from_sample_lag']=sum(r['sample_lag']!=r['feedback_lag'] for r in cells)
        result['raw_timing_changes']=sum(r['dense_lag']!=r['dense_current'] for r in cells)
        summary[kind]=result
    put(out/'summary.json',dict(id=out.name,source=head(),rows=len(samples),table_sha=sha(out/'clocks.csv'),
        inputs=sha(src/'summary.json'),by_probe=summary,updates=0,physics_steps=0,
        scope='Truth 201 samples ending at k; lag repeats the whole window at k-2ms. Sample current/lag decimates raw with endpoints. Feedback uses saved controller readings. Descriptive windows, not independent trials. Differences need not add.',**FLAGS))
    print(summary)
if __name__=='__main__':main()
