"""PC-side matched native check. Read numerical differences on D57; do not copy raw arrays."""
from pathlib import Path
import subprocess,json
SRC=r"""
from pathlib import Path as P
import numpy as np, hashlib,json,os
root=P('/root/autodl-tmp')
pool=root/'MCP-RL-w61-joint/work/w61/pool/jobs'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
out={}
for f in sorted(pool.glob('P04-dev-S6-ground-*.json')):
    t=read(f);d=P(t['runtime'])/'work/p04'/f.stem
    state=d/'result.json' if (d/'result.json').exists() else d/'status.json'
    if not state.exists():continue
    r=read(state)
    if not (d/'parent.json').is_file():continue
    parent=sha(d/'parent.json')
    for card in r['spec']['cards']:
        k=card+'-memory_off'
        if k not in r['rows']or not (d/k/'result.json').exists():continue
        ref=r['rows'][k];p=d/k/'signals.npz'
        assert sha(p)==ref['clock_sha256'] and ref['parent_sha256']==parent
        with np.load(p)as z:base={a:z[a]for a in ('applied_ctrl','raw_fz','trace')}
        for arm in r['spec']['arms']:
            key=card+'-'+arm
            if k==key or key not in r['rows']or not(d/key/'result.json').is_file():continue
            branch=r['rows'][key]
            q=d/key/'signals.npz'
            assert sha(q)==branch['clock_sha256'] and branch['parent_sha256']==parent
            events=read(d/key/'memory.json')['records']
            diff=[e for e in events if abs(e['delta'])>1.e-9]
            assert len(diff)==branch['memory']['corrections']
            allowed=diff[0]['tick']-branch['window'][0] if diff else None
            proof=dict(parent=parent,reference=sha(p),subject=sha(q),queries=len(events),nonzero=len(diff),
                   revisit_changes=branch['memory']['revisit_changes'],out_of_range_coordinates=sum(e['clipped']for e in events),
                   intervention_ms=None if not diff else int(2*allowed),current_status=r['status'])
            assert all(abs(sum(e['original_pd9_target'])-sum(e['new_target']))<1e-8 and e['observed_before']<=e['time']+1e-9 for e in events)
            with np.load(q)as z:
                for name,tick in [('applied_ctrl',2.),('raw_fz',.2),('trace',2.)]:
                    n=min(len(z[name]),len(base[name]))
                    ids=np.flatnonzero((base[name][:n]!=z[name][:n]).any(1))
                    proof[name+'_ms']=float(ids[0]*tick)if len(ids)else None
                    if len(ids):assert allowed is not None and ids[0]*tick>=allowed*2-1e-6,(key,name,'unexplained prefix divergence')
            proof['physical_response']=all(proof[a+'_ms']is not None for a in ('applied_ctrl','raw_fz','trace'))
            proof['both_complete']=bool(branch['completed']and ref['completed'])
            proof['success']=[ref.get('success'),branch.get('success')]
            if proof['both_complete']:
                proof['delta']={a:branch[a]-ref[a]for a in ('directed_progress_m','work_J','slip_m','peak_force_N')}
            out[f.stem[8:]+'/'+key]=proof
print(json.dumps(out,allow_nan=False))
"""
if __name__=='__main__':
    cmd="export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1; nice -n 16 /root/autodl-tmp/MCP-RL-p04-be0690138246/work/envs/d57/bin/python -B -"
    rows=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=SRC.encode()))
    dest=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06'
    (dest/'field-audit.json').write_bytes((json.dumps(rows,indent=1,sort_keys=True)+'\n').encode())
    print(len(rows),'comparisons',sum(v['physical_response']for v in rows.values()),'observed responses')
