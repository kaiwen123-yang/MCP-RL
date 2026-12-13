"""PC read-only proof of the first J6 response. No simulations or weight changes."""
import json,subprocess
from pathlib import Path
DEST=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06j'
query=r"""
import numpy as np,json,torch,os
from pathlib import Path
from p04 import closed_audit as ca,closed_policy as policy
from p04.native_review import sha,read
from p02x.resident import POOL
torch.set_num_threads(1)
def load(stage,arm):
    job='P04-dev-J6-'+stage+'-72'
    t=read(POOL/'jobs'/(job+'.json'));assert t['state']=='ended' and t['exit_code']==0
    folder=Path(t['runtime'])/'work/p04'/job
    d=folder/('short_brake-'+arm)
    rec=read(d/'result.json');p=read(folder/'parent.json')
    assert rec['completed'] and rec['success'] and not rec['hard']['bad_ticks']
    x,y=ca.verify_branch(d,p,rec,False)
    return x,y,p['stamp'],sha(d/'result.json')
a,b=load('cal','pd9'),load('live','lf')
assert a[2]==b[2]
v=ca.compare(['pd9','lf'],a[1],b[1],a[0],b[0])
actor,meta=policy.load_actor()
items=[]
for e in b[1]['events']:
    o=np.array(e['obs'],dtype=np.float32)
    m,z,_,_=policy.decode(actor,o)
    assert m==e['mode'] and np.array_equal(z,e['action'])
    alt=o.copy()
    k=e['tick']-b[1]['origin']
    alt[list(ca.COLUMNS)]=b[1]['measured'][k]
    assert set(np.flatnonzero(o!=alt))<=set(ca.COLUMNS)
    mode,other,_,_=policy.decode(actor,alt)
    items.append(dict(tick=e['tick'],actual_mode=m,actual_action=z,measured_z_mode=mode,measured_z_action=other,
                      different=bool(m!=mode or not np.array_equal(z,other))))
v.update(actor_z_only=items,actor_z_only_changed=sum(x['different']for x in items),
         actor_sha=meta['checkpoint_sha256'],parent=a[2],pd9_sha=a[3],lf_sha=b[3],
         note='Paired trajectories include feedback. The four-column check on LF observations is a proposal-only counterfactual. No alternate actions applied.')
print(json.dumps(v,default=ca.native,allow_nan=False))
"""
if __name__=='__main__':
    cmd='cd /root/autodl-tmp/MCP-RL-p04-40688d9ac5af; export CODEX_HOOK=0; source scripts/autodl_d57_env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/scripts:$PYTHONPATH"; nice -n 15 python -B -'
    z=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','-T','autodl-d57',cmd],input=query.encode()))
    (DEST/'pilot.json').write_bytes((json.dumps(z,sort_keys=True,indent=1)+'\n').encode())
    print('proposal changes',z['actor_z_only_changed'],len(z['actor_z_only']))
    print({k:v['first_ms'] for k,v in z['differences'].items() if v})
