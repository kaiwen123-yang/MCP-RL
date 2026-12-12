"""Read-only aligned rollout audit of E12, on D57 via SSH. No physics, training or control."""
from pathlib import Path
import hashlib,json,subprocess
def calc():
    import numpy as np
    import itertools,collections
    d=Path('MCP-RL-p04-7ee71535e4d5/work/p04')
    names=('now','lag30','straight')
    def digest(f):
        with f.open('rb')as src:
            h=hashlib.sha256()
            for b in iter(lambda: src.read(1048576),b''):h.update(b)
            return h.hexdigest()
    def load(p):
        n='keep_raw-7422-'+p
        r=json.loads((d/('P04-dev-E12eval-'+n)/'summary.json').read_bytes())
        f=Path(r['recordings'])/'commands.npz';h=r['metrics']['artifact_sha256']
        assert digest(f)==h
        with np.load(f)as z:
            q={k:z[k]for k in ('q0','v0','pose','ctrl','vel','restart','first','request','omega','bias','cue','down_N')}
        path=d/('P04-dev-E12score-'+n)/'cases.npz'
        with np.load(path)as z:
            c={k:z[k]for k in ('world','stop','restart','full','directed_dense_joint','exchange_joint','post_switch_count','post_switch_at','pre_switch_count')}
        assert np.array_equal(c['world'],np.flatnonzero(q['restart']>=0))
        assert int(c['full'].sum())==320 and len(set(c['world'].tolist()))==320
        return q,c,dict(panel=p,command_sha=h,cases_sha=digest(path),directed_dense=int(c['directed_dense_joint'].sum()),
            post_switch=int((c['post_switch_count']>0).sum()),exchange_joint=int(c['exchange_joint'].sum()))
    s=[load(p)for p in names];out={'panels':[x[2]for x in s],'pairs':[]}
    for (a,x,m),(b,y,n)in itertools.combinations(s,2):
        pair=[m['panel'],n['panel']]
        assert all(np.array_equal(a[k],b[k])for k in ('q0','v0','restart','request','cue','bias','down_N'))
        assert all(np.array_equal(x[k],y[k])for k in ('world','stop','restart'))
        ids=x['world'];r=x['restart'];idx=(r-1,ids)
        extra=30 if pair[0]=='lag30' else 0
        mask=np.arange(600)[:,None]<(r+extra)[None,:]
        assert (a['omega'][:,ids][mask]==b['omega'][:,ids][mask]).all()
        xyz=np.linalg.norm(a['pose'][idx][:,:3]-b['pose'][idx][:,:3],axis=1)*1000
        delta=np.linalg.norm(a['pose'][:,ids,:3]-b['pose'][:,ids,:3],axis=2)*1000
        maxgap=np.max(np.where(np.arange(600)[:,None]<r[None,:],delta,0.),axis=0)
        q=dict(names=pair,matching_commands_until_release_plus_ms=extra*20,
          pre_release_any_xyz_diff=int((maxgap>0).sum()),pre_release_xyz_gt_1mm=int((maxgap>1).sum()),
          final_tick_before_release_mm_p50_p95_max=np.percentile(xyz,[50,95,100]).tolist(),
          different_pre_switch=int((x['pre_switch_count']!=y['pre_switch_count']).sum()))
        if extra:
            hit=lambda c:(c['post_switch_at']>=0)&(c['post_switch_at']<300)
            q.update(switch_in_first_600ms=[int(hit(c).sum())for c in (x,y)],different_first600ms=int((hit(x)!=hit(y)).sum()))
        out['pairs'].append(q)
    out['exchange_joint_now_lag_straight'] = dict(collections.Counter(''.join('1'if y else'0' for y in v) for v in zip(*[x[1]['exchange_joint'] for x in s])))
    out['meaning']='Commands and starting states match before the intervention. Realized pre-release states are not identical. Descriptive only.'
    return out
if globals().get('ON_D57'):
    print(json.dumps(calc(),allow_nan=False))
elif __name__=='__main__':
    f=Path(__file__)
    cmd="cd /root/autodl-tmp; export CUDA_VISIBLE_DEVICES='' CODEX_HOOK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 16 MCP-RL-p04-25b5b6a178ed/work/envs/d57/bin/python -B -"
    s=f.read_bytes()
    report=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=b'ON_D57=True\n'+s))
    f.with_name('时序复核7422.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report['pairs'])
