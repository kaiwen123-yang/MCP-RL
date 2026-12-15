"""Secondary trajectory-consistency diagnostic. Does not create a fifth intervention.
The rule is chosen after viewing 05 and 49. No score or registration is changed.
"""
import json,subprocess
from pathlib import Path
D=Path(__file__).resolve().parents[3]/'results/terrain_memory/p06j/impact'
CHECK=r"""
import numpy as np,json
from pathlib import Path
from p04.native_review import sha,read
def observe(root):
    with np.load(root/'trajectory.npz') as z:
        assert 'material_mask4' in str(z['fields'])
        t=z['control']
    r=read(root/'result.json');a,b=r['window']
    assert r['completed'] and t.shape==(r['ticks'],111)
    flags=t[:,106:110].astype(bool)
    exits=np.flatnonzero((flags[:-1]&~flags[1:]).any(1))+1
    return flags,exits[exits>=b-a],a,b,sha(root/'trajectory.npz')
out=[]
for p in items:
    u,v=Path(p['base']),Path(p['treatment'])
    assert sha(u/'result.json')==p['base_sha'] and sha(v/'result.json')==p['treatment_sha']
    m,x,a,b,h=observe(u);n,y,c,d,g=observe(v)
    assert a==c and b==d
    first=p['cut']
    assert np.array_equal(m[:first],n[:first])
    def onset(q):return int(q[0]) if len(q) else None
    pre=onset(x);alt=onset(y)
    # Information from a later state cannot justify choosing the earlier action.
    if pre is None:result='base_no_trigger'
    elif pre<=first and pre==alt:result='combined_trigger_before_edit'
    else:result='requires_fresh_closed_loop'
    out.append(dict(parent=p['parent'],card=p['card'],base_exit_ms=None if pre is None else 2*(a+pre-b),
      combined_exit_ms=None if alt is None else 2*(a+alt-b),first_edit_ms=p['edit'],consistent_path=result,
      base_trajectory_sha=h,combined_trajectory_sha=g))
print(json.dumps(out))
"""
def main():
    data=json.loads((D/'status.json').read_bytes());items=[]
    for job,s in data['jobs'].items():
        z=s.get('records',{})
        for name,info in z.get('paired',{}).items():
            if not name.endswith('-combined') or not info.get('common_valid'):continue
            card=name.split('-')[0];x=z['controls'][card];y=z['observed'][name]
            items.append(dict(parent=int(job.split('-')[-1]),card=card,base=x['source'],treatment=y['source'],
              base_sha=x['receipt'],treatment_sha=y['receipt'],cut=info['prefix_ticks'],edit=info['edit_ms']))
    cmd='cd /root/autodl-tmp/MCP-RL-p04-f29777866d3d;source scripts/autodl_d57_env.sh;export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD/scripts:$PYTHONPATH;nice -n 15 python -B -'
    rows=json.loads(subprocess.check_output(['ssh','-T','autodl-d57',cmd],input=('items='+repr(items)+'\n'+CHECK).encode()))
    result=dict(scope='Post-hoc consistency of actual inputs and intervention onset. No new rollout, no causal benefit claimed.',rows=rows)
    (D/'transition.json').write_bytes((json.dumps(result,indent=1)+'\n').encode())
    print('trajectory pairs',len(rows))
if __name__=='__main__':main()
