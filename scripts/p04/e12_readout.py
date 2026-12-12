"""PC report from closed E12 ledgers; --fetch streams a read-only CSV audit over SSH.
No rollouts, model updates or unregistered W61 jobs. Retain both paired failure counts.
"""
from pathlib import Path
import csv, json, subprocess, sys, hashlib, itertools
ROOT=Path(__file__).resolve().parents[2]/'results/terrain_memory/p04'
DEST=ROOT/'e12'
SEEDS=(7321,7422,7523)
ARMS=('keep_raw','drop_raw','keep_avg','drop_avg')
PANELS=('now','lag30','straight')
def read(f):return json.loads(f.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,rows):
    with (DEST/name).open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
def load(arm,seed,panel,hashes):
    import numpy as np
    def find(k):
        r=read(Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs')/(k+'.json'))
        assert r['job']==k and r['state']=='ended' and r['exit_code']==0
        return Path(r['runtime'])/'work/p04'/k
    k=f'P04-dev-E12score-{arm}-{seed}-{panel}'
    d=find(k);src=d/'summary.json';s=read(src)
    assert s['id']==k and s['ok'] and sha(src)==hashes[k]
    e=find(s['parent'])/'summary.json'
    assert sha(e)==s['parent_sha']
    r=read(e);p=Path(r['recordings'])/'commands.npz'
    assert r['checkpoint']==s['checkpoint'] and sha(p)==r['metrics']['artifact_sha256']
    assert sha(d/'cases.npz')==s['files']['cases.npz']
    with np.load(p) as z:
        a={k:z[k] for k in ('q0','v0','pose','ctrl','first','omega','request','down_N','bias','cue','restart')}
    with np.load(d/'cases.npz') as z:
        c={k:z[k] for k in ('world','restart','stop','post_switch_at','exchange_joint','directed_dense_joint','fall','full')}
    assert len(c['world'])==320 and np.array_equal(c['world'],np.flatnonzero(a['restart']>=0))
    assert all(c[k].sum()==s['stops'][k] for k in ('fall','full','exchange_joint','directed_dense_joint'))
    return a,c
def pairs(seed,arm,hashes):
    import numpy as np
    data={p:load(arm,seed,p,hashes) for p in PANELS}
    for l,r in itertools.combinations(PANELS,2):
        (a,x),(b,y)=data[l],data[r]
        assert all(np.array_equal(a[k],b[k]) for k in ('q0','v0','request','cue','bias','down_N','restart'))
        assert all(np.array_equal(x[k],y[k]) for k in ('world','restart','stop'))
        ids=x['world'];restart=x['restart']
        extra=30 if l=='lag30' else 0
        change=(a['omega'][:,ids]!=b['omega'][:,ids])
        assert change.any(0).all() and np.array_equal(change.argmax(0),restart+extra)
        end=np.minimum(a['first'][ids],b['first'][ids])
        both=end>=restart;until=restart+extra;ok=(end>=until)&(until>0)
        nonempty=np.minimum(end,until)>0
        delta=np.linalg.norm(a['pose'][:,ids,:3]-b['pose'][:,ids,:3],axis=-1)*1000
        def final(m,t):
            return round(float(np.median(delta[t[m]-1,np.flatnonzero(m)])),6) if m.any() else None
        mask=np.arange(600)[:,None]<np.minimum(end,until)[None,:]
        cmd=np.max(abs(a['ctrl'][:,ids]-b['ctrl'][:,ids]),axis=-1)
        peak=np.where(mask,delta,0.).max(0)
        rec=dict(seed=seed,arm=arm,left=l,right=r,matched_commands_after_release_ms=extra*20,
            stops=320,reach_release=int(both.sum()),reach_change=int(ok.sum()),observed=int(nonempty.sum()),
            ctrl_exact_observed=int(((np.where(mask,cmd,0.).max(0)==0)&nonempty).sum()),
            xyz_over_1mm_observed=int(((peak>1)&nonempty).sum()),
            release_xyz_mm_median=final(both,restart),change_xyz_mm_median=final(ok,until),
            switch600_left=None,switch600_right=None,disagree600=None,
            left_only_joint=int((x['exchange_joint']&~y['exchange_joint']).sum()),
            right_only_joint=int((~x['exchange_joint']&y['exchange_joint']).sum()))
        if extra:
            def hit(z):return (z['post_switch_at']>=0)&(z['post_switch_at']<300)
            rec.update(switch600_left=int((hit(x)&ok).sum()),switch600_right=int((hit(y)&ok).sum()),
                       disagree600=int(((hit(x)!=hit(y))&ok).sum()))
        yield rec
def remote():
    result=[]
    for seed in SEEDS:
        f=Path('/root/autodl-tmp/MCP-RL-p04-7ee71535e4d5/work/p04')/f'P04-dev-E12compare-{seed}/summary.json'
        assert sha(f)==pins[str(seed)]
        for arm in ARMS:result.extend(pairs(seed,arm,read(f)['inputs']))
    print(json.dumps(result,allow_nan=False))
def main():
    DEST.mkdir(exist_ok=True)
    s=read(ROOT/'receipts/E12seeds.json')
    assert s['ok'] and tuple(s['seeds'])==SEEDS and len(s['actors'])==12
    assert s['evaluation_rows']==13824 and s['scheduled_stops']==11520
    assert s['new_training_steps']==9227468800 and s['new_eval_steps']==806400000
    assert len({v['actor_sha256'] for v in s['actors'].values()})==12
    pins={str(k):sha(ROOT/f'receipts/E12compare-{k}.json') for k in SEEDS}
    assert all(s['inputs']['P04-dev-E12compare-'+k]==v for k,v in pins.items())
    if '--fetch' in sys.argv:
        code=Path(__file__).read_text(encoding='utf-8-sig').split('def main():')[0]
        code=code.replace("ROOT=Path(__file__).resolve().parents[2]/'results/terrain_memory/p04'","ROOT=Path.cwd()")
        cmd="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1; nice -n 15 /root/autodl-tmp/MCP-RL-p04-7ee71535e4d5/work/envs/d57/bin/python -B -"
        x=json.loads(subprocess.check_output(['ssh','-T','autodl-d57',cmd],input=(code+'\npins='+repr(pins)+'\nremote()\n').encode()))
        assert len(x)==36 and next(t['disagree600'] for t in x if t['seed']==7422 and t['arm']=='keep_raw' and t['left']=='lag30')==48
        write('prefix.csv',x)
    records=[]
    for i,seed in enumerate(SEEDS):
        for a in ARMS:
            for p in PANELS:
                k=f'P04-dev-E12score-{a}-{seed}-{p}'
                raw=s['all384'][k]
                t=s['panels'][p]['stops_by_seed'][a][i]
                assert t['n']==320 and raw['n']==384
                assert t['fall']==sum(t[k] for k in ('fall_pre','fall_wait','fall_early','fall_late'))
                row=dict(seed=seed,arm=a,panel=p,all_n=384,all_full=raw['completed'],all_fall=raw['fall'])
                for key in ('n','full','fall','fall_pre','fall_wait','fall_early','fall_late','joint_limit','nonfinite','valid_post',
                            'position_ok','directed_dense_joint','post_switch_full','exchange_joint'):row[key]=t[key]
                for key in ('post_m','post_J','post_J_per_m'):row[key+'_median']=t[key][1] if t[key] else None
                records.append(row)
    write('cells.csv',records)
    print('Independent weights',len(s['actors']),'rows',len(records),'new train / eval physics',s['new_training_steps'],s['new_eval_steps'])
if __name__=='__main__':main()
