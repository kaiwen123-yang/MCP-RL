"""Review the actual material input vectors without re-querying the networks."""
from night_native import cmd,dst
import csv,json,subprocess
source=r'''
import numpy as np,json,hashlib
from pathlib import Path as P
B=P('/root/autodl-tmp')
pool=B/'MCP-RL-w61-joint/work/w61/pool/jobs'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
out=[]
for p in sorted(pool.glob('P04-dev-S6-ground-*.json')):
    parent=P(read(p)['runtime'])/'work/p04'/p.stem
    arm=read(parent/'result.json')
    files=read(parent/'receipt.json')['files']
    if not arm['rows']:continue
    for label,r in arm['rows'].items():
        f=parent/label
        for a in ('features.npz','memory.json'):
            assert sha(f/a)==files[label+'/'+a]
        with np.load(f/'features.npz') as z:x=z['features']
        trace=read(f/'memory.json')['records']
        assert x.shape==(len(trace),2,70)
        name=label.split('-')[-1]
        dim={'memory_current':1,'memory_stats':6,'memory_trace':70,'memory_off':70}[name]
        age=x[:,:,1].ravel()
        pre=np.array([a['previous_visit']for a in trace]).ravel().astype(bool)
        pred=np.array([a['prediction']for a in trace],dtype=float).ravel()
        mass=read(parent/'parent.json')['mass']
        sat=sum(abs(a['request'])>1e-6 and np.isclose(abs(a['request']),.015*9.81*mass,rtol=1e-6)for a in trace)
        total=len(age)*dim
        row=dict(parent=p.stem.split('-')[-1],arm=name,queries=len(trace),cells=len(age),marked_prior=int(pre.sum()),
                 age0=int((age<1.e-8).sum()),age_gt40ms=int((age>.04).sum()),max_age_s=float(age.max(initial=0)),
                 height_equal=int(np.isclose(x[:,:,0],x[:,:,2],rtol=0.,atol=1e-8).sum()),prior_age0=int(((age<1e-8)&pre).sum()),
                 clipped_inputs=sum(a['clipped'] for a in trace),active_inputs=total,
                 queries_with_clip=sum(a['clipped']>0 for a in trace),pred0=int((pred==0).sum()),
                 pred200=int((pred==200).sum()),requests_at_cap=int(sat),features_sha=files[label+'/features.npz'])
        assert row['clipped_inputs']==r['memory']['clipped']
        out.append(row)
print(json.dumps(out,allow_nan=False))
'''
if __name__=='__main__':
    rows=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=source.encode()))
    assert len(rows)==44
    with (dst/'memory-input.csv').open('w',encoding='utf8',newline='')as file:
        wr=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
    print(len(rows),'input checks')
