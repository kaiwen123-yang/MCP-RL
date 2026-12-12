"""Observe realization drift before the yaw perturbation in E12. No resimulation."""
from p04 import e12_compare as cp,e12_score as sc,e12_eval as ev
from p02x.resident import read,put,ROOT,head
from p02x.ladder import sha
from p04.material_pulses import write_csv
from pathlib import Path
import numpy as np,os,sys,itertools
def quant(x):
    return np.percentile(x,[5,50,95,100]).tolist() if len(x) else None
def first_jump(x,level):
    ids=np.flatnonzero(x>level)
    return int(ids[0]) if ids.size else None
def panel(arm,seed,p,hashes):
    d=ev.closed(sc.key(arm,seed,p))
    assert sha(d/'summary.json')==hashes[d.name]
    report=read(d/'summary.json')
    r=read(ev.closed(report['parent'])/'summary.json')
    f=Path(r['recordings'])/'commands.npz'
    assert sha(f)==r['metrics']['artifact_sha256']
    with np.load(f) as x:
        assert ev.verify_matrix(x,p)==report['matrix_sha']
        q={k:x[k] for k in ('q0','v0','pose','vel','ctrl','restart','first','reason','groups','omega','request','cue','bias','down_N')}
    return q,report
def pair(a,b,i):
    end=int(a['restart'][i]);stop=end>=0
    # lag30 and straight remain command-matched another 30 decisions.
    changes=np.flatnonzero(a['omega'][:,i]!=b['omega'][:,i])
    until=int(changes[0]) if len(changes) else 600
    assert (stop and until in (end,end+30)) or (not stop and until==600)
    assert all(np.array_equal(a[k][:until,i],b[k][:until,i]) for k in ('omega','request','cue','bias','down_N'))
    trunc=int(min(a['first'][i],b['first'][i],until))
    row=dict(world=i,group=str(a['groups'][i//32]),stop=stop,possible=until,reached=trunc==until,ticks=trunc,
             only_left_failed=int(a['first'][i]<until<=b['first'][i]),only_right_failed=int(b['first'][i]<until<=a['first'][i]))
    for name,tol in (('ctrl',.01),('vel',.01),('pose',.001),('xyz',.001)):
        k='pose' if name=='xyz' else name
        delta=a[k][:trunc,i]-b[k][:trunc,i]
        gap=np.linalg.norm(delta[:,:3],axis=1) if name=='xyz' else abs(delta).max(1)
        row.update({name+'_exact':bool(trunc and not np.any(gap)),name+'_first_diff_tick':first_jump(gap,0.),
             name+'_first_above_tick':first_jump(gap,tol),name+'_initial_diff':float(gap[0]) if trunc else None,
             name+'_max':float(gap.max()) if trunc else None})
    return row
def pack(rows):
    out=dict(n=len(rows),observed=sum(r['ticks']>0 for r in rows),reached=sum(r['reached'] for r in rows),only_left_fail=sum(r['only_left_failed'] for r in rows),
             only_right_fail=sum(r['only_right_failed'] for r in rows))
    for k in ('ctrl','vel','pose','xyz'):
        def col(s):return [r[k+s] for r in rows if r[k+s]!=None]
        out[k]=dict(exact=sum(col('_exact')),first_diff_tick=quant(col('_first_diff_tick')),
                    n_above=len(col('_first_above_tick')),first_above_tick=quant(col('_first_above_tick')),
                    initial_gap=quant(col('_initial_diff')),max_gap=quant(col('_max')))
    return out
def main(seed):
    assert seed in cp.SEEDS and os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0'
    src=ev.closed(cp.key(seed))/'summary.json';compare=read(src)
    dest=ROOT/'work/p04'/f'P04-dev-E12drift-{seed}';dest.mkdir(exist_ok=False)
    pairs={};groups=[];traces=[]
    for arm in cp.ARMS:
        trials={}
        for p in cp.PANELS:
            x,s=panel(arm,seed,p,compare['inputs'])
            trials[p]=x
            for g,y in s['by_group'].items():
                groups.append(dict(arm=arm,seed=seed,panel=p,group=g,**{k:y[k] for k in
                    ('n','full','fall','fall_pre','fall_wait','fall_early','fall_late','directed_dense_joint','position_ok','post_switch_full','exchange_joint')}))
        for l,r in itertools.combinations(cp.PANELS,2):
            a,b=trials[l],trials[r]
            assert all(np.array_equal(a[k],b[k]) for k in ('q0','v0','restart','groups'))
            key=arm+'__'+l+'__'+r
            data=[pair(a,b,i) for i in range(384)]
            pairs[key]={k:pack([v for v in data if v['stop']==flag]) for k,flag in [('scheduled',True),('unchanged',False)]}
            traces.extend(dict(item,arm=arm,left=l,right_panel=r) for item in data)
    write_csv(dest/'prefix.csv',traces);write_csv(dest/'strata.csv',groups)
    put(dest/'summary.json',dict(id=dest.name,source=head(),seed=seed,comparison_sha=sha(src),pairs=pairs,
        files={p.name:sha(p) for p in dest.iterdir()},observations=len(traces),simulation_steps=0,
        scope='Tick j uses the decision input at 20*j ms and the resulting state at 20*(j+1) ms. Compare only before either first failure and the first actual yaw command difference. Empty histories never count as exact. Same initial state and commands do not imply paired dynamics. Max absolute control >0.01 rad; XYZ norm >1 mm. Pose and velocity component maxima mix units. Quantiles P05,50,95,max.'))
    print(seed,len(groups),len(traces))
if __name__=='__main__':main(int(sys.argv[1]))
