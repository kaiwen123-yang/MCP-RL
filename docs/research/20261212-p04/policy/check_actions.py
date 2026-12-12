"""Run only CPU inference on already sealed command records, never a simulation."""
import json,subprocess,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
source=r'''
from pathlib import Path
import json,hashlib,sys,collections
import numpy as np,torch
from p04 import closed_policy as mod
torch.set_num_threads(1)
def read(f): return json.loads(f.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def distribution(a):
    if not len(a):return None
    x=np.abs(np.array(a,dtype=float))*1000.
    return dict(median=np.median(x,0).tolist(),maximum=x.max(0).tolist(),mean=x.mean(0).tolist())
def branch(f):
    p=f.parent
    r=read(f)
    conf=read(p/'policy.json')
    assert sha(p/'policy.json')==r['hybrid_rl']['log_sha256']
    assert sha(p/'consumption.json')==r['consumption_sha256']
    assert sha(p/'feedback.npz')==r['feedback_sha256']
    origin=read(p/'consumption.json')
    assert mod._sha(mod._canonical(conf['events']))==conf['events_sha256']
    assert sha(Path(mod.__file__))==conf['adapter_sha256']
    actor,d=mod.load_actor(conf['seed'],conf['method'])
    assert d['checkpoint_sha256']==conf['checkpoint_sha256']
    with np.load(p/'feedback.npz',allow_pickle=False) as z:
        predicted=z['median'];ready=z['ready']
    assert len(conf['events'])==len(r['commits'])==len(origin['commits'])
    delta=[];paired=[];changed=0;ns=0;diff=[];modes=[]
    t0=r['window'][0]
    for event,raw,bound in zip(conf['events'],r['commits'],origin['commits']):
        obs=np.array(event['obs'],dtype=np.float32)
        assert event['obs_sha256']==mod._sha(obs.tobytes())
        k=event['tick']-t0
        assert raw['commit_id']==bound['id']==event['commit_id']
        assert event['tick']==bound['issued'] and event['tick']>=r['window'][1]
        assert raw['action']==event['action']==bound['action']
        mode,cmd,_,_=mod.decode(actor,obs)
        assert mode==event['mode'] and np.max(abs(cmd-event['action']))<1e-7
        delta.append(cmd-[0.,0.,0.,.07]);modes.append(mode)
        if bound['lift'] is not None:ns+=1
        if not ready[k]:continue
        x=obs.copy();y=obs.copy()
        x[[63,66,69,72]]=raw['actual_force_N']
        y[[63,66,69,72]]=predicted[k]
        assert np.array_equal(obs,x if conf['force_mode']=='native' else y)
        a,u,_,_=mod.decode(actor,x)
        b,v,_,_=mod.decode(actor,y)
        paired.append(v-u);changed+=int(a!=b)
        diff.append(float(np.max(np.abs(x-y))))
    return dict(id=p.parent.name,arm=r['arm'],completed=r['completed'],success=r.get('success'),error=r.get('stop'),
       method=conf['method'],seed=conf['seed'],force_mode=conf['force_mode'],n=len(delta),
       mode_count=dict(collections.Counter(modes)),realized_swings=ns,policy_SHA=sha(p/'policy.json'),
       result_SHA=sha(f),first=delta[0].tolist() if delta else None,delta_vs_B0_mm_ms=distribution(delta),
       common_inputs=len(paired),z_swapped_mode_changes=changed,force_change_N_max=max(diff,default=None),
       force_change_N_median=np.median(diff) if diff else None,estimated_z_minus_true_z_mm_ms=distribution(paired),
       target_m=r.get('directed_progress_m'),work_J=r.get('work_J'))
root=Path('work/p04')
reports=[];rejected=[]
for f in sorted(root.glob('P04-dev-CLjoint-*/short_brake-ppo*/result.json')):
    try: reports.append(branch(f))
    except Exception as e:
        import traceback
        rejected.append(dict(path=str(f),issue=traceback.format_exc()))
print(json.dumps(dict(reports=reports,issues=rejected,fields_order='fore_aft_mm,side_signed_mm,apex_mm,delay_ms',
     scope='Actual historical command checks and per-event offline substitution of only four observed force channels; no intervention rollout',
     new_simulation_steps=0,training_updates=0),allow_nan=False))
'''
cmd="cd /root/autodl-tmp/MCP-RL-p04-bdd811269b2d && export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=$PWD/scripts:$PWD/src && exec nice -n 18 work/envs/d57/bin/python -B -"
data=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=source.encode()))
if data['issues']:print(data['issues'][:2]);raise RuntimeError('failed to reconcile receipts')
if data['reports']:
    (here/'actions.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    for r in data['reports']:
        print(r['id'],r['arm'],r['n'],r['realized_swings'],r['success'],r['delta_vs_B0_mm_ms']['median'],r['estimated_z_minus_true_z_mm_ms']['median'])
else:
    print('No sealed PPO result present yet')

