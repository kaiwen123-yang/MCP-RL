"""Compress the four measured CLjoint-02 trajectories into an on-device viewer dataset.
The original files remain in D57 / Release. No policy, physics or training step is run.
"""
from pathlib import Path
import json,hashlib,subprocess as sp
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def collect():
    import numpy as np
    B=Path('/root/autodl-tmp')
    job='P04-dev-CLjoint-02';j=read(B/'MCP-RL-w61-joint/work/w61/pool/jobs'/(job+'.json'))
    assert j['state']=='ended'and j['exit_code']==0
    base=Path(j['runtime'])/'work/p04'/job;summary=read(base/'result.json')
    assert len(summary['rows'])==4 and summary['status']=='complete'
    out=dict(job=job,source=Path(j['runtime']).name,release=None,paired=[],axes=['FL','FR','RL','RR'],hz=500,rows={})
    for t,a in summary['rows'].items():
        d=base/t;r=read(d/'result.json')
        assert r['clock_sha256']==sha(d/'signals.npz')==a['clock_sha256']
        assert r['feedback_sha256']==sha(d/'feedback.npz') and r['parent_sha256']==sha(base/'parent.json')
        assert r['completed'] and r['success']and r['hard']['bad_ticks']==0 and r['hard']['rows']==427500
        assert r['consumption_sha256']==sha(d/'consumption.json')
        ctrl=read(d/'consumption.json')
        with np.load(d/'signals.npz')as z:
            tr=z['trace'];F=z['raw_fz'];U=z['applied_ctrl'];fm=z['measured']
        with np.load(d/'feedback.npz')as z:
            med=z['median']
        with np.load(d/'transfer.npz')as z:
            edits=z['rows']; fields=str(z['fields']).split()
        with np.load(d/'trajectory.npz')as z:a=z['control']
        assert np.array_equal(a[:,38:50],U.astype('f'))
        assert len(a)==len(tr)==len(med)==2250 and len(F)==22500
        origin,b=r['window'];i=b-origin
        assert i==250
        adjust=np.zeros((len(a),4))
        for e in edits:
            v=dict(zip(fields,e));k=int(v['tick'])-origin;L=int(v['i']);R=int(v['j'])
            assert np.array_equal(med[k,[L,R]],e[3:5]) and k<i
            adjust[k,L]=v['delta'];adjust[k,R]=-v['delta']
        q=dict(arm=r['arm'],net_m=r['directed_progress_m'],work=r['work_J'],slip=r['slip_m'],
            peak=r['peak_force_N'],hard=r['hard']['rows'],violations=r['hard']['bad_ticks'],calls=r['actual_launches'],
            committed=len(ctrl['commits']),loaded=r['post_release_pair_events'][:2],coverage=r['transfer']['nonzero_applied'],
            clock=r['clock_sha256'],release_index=i,model=r.get('model',{}).get('binding',{}).get('id'))
        if ctrl['actor']=='ppo':
            policy=read(d/'policy.json');assert policy['n']==len(ctrl['commits'])
            q['ppo_mode']=[e['mode']for e in policy['events']]
            q['ppo_force']=policy['force_mode']
            for e in policy['events']:
                k=e['tick']-origin
                assert k>=i and np.array_equal(e['actor_force_z_N'],med[k])
                assert np.array_equal(np.asarray(e['obs'])[[63,66,69,72]],med[k].astype('f'))
        # 2 ms exact observations, not interpolation of 5 kHz reaction.
        q['dx_cm']=np.round((tr[:,3]-tr[0,3])*100,4).tolist()
        q['mean_load_N']=np.round(fm,3).tolist()
        q['estimate_N']=np.round(med,3).tolist()
        q['adjust_N']=np.round(adjust,5).tolist()
        q['body_speed']=np.round(tr[:,6],5).tolist()
        q['timeline']=[dict(issued=2*(v['issued']-b),lift=None if v['lift']is None else 2*(v['lift']-b),pair=v['pair'],action=v['action'])for v in ctrl['commits']]
        out['rows'][r['arm']]=q
    out['release']=[a for a in read(B/'P04-release-20261212-d57/delivery.json')['assets']if job in a['name']]
    return out
if globals().get('SERVER'):
    print(json.dumps(collect(),allow_nan=False))
elif __name__=='__main__':
    cmd="cd /root/autodl-tmp; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CODEX_HOOK=0; nice -n 17 MCP-RL-p04-bdd811269b2d/work/envs/d57/bin/python -B -"
    out=json.loads(sp.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=b'SERVER=True\n'+Path(__file__).read_bytes()))
    dest=Path(__file__).with_name('四组运动读数.json')
    dest.write_text(json.dumps(out,separators=(',',':'),ensure_ascii=False),encoding='utf8')
    for k,row in out['rows'].items():print(k,row['model'],row['committed'],row['calls'],[x['confirmed_load_ms'] for x in row['loaded']])
    print(dest.stat().st_size,[r['id']for r in out['release']])
