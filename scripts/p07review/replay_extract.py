"""PC-only pull of five paired P07 coupled cases. No training, controller or time integration.
python -B scripts/p07review/replay_extract.py <scratch>
"""
from pathlib import Path
import subprocess as sp, sys, json, hashlib, zipfile, numpy as np, io

PAIRS = [
    ("fall", "now", 379, 7911, 7912),
    ("fall", "straight", 352, 7914, 7912),
    ("fall", "lag30", 357, 7913, 7912),
    ("stop", "now", 94, 7911, 7913),
    ("stop", "now", 95, 7915, 7912),
]
SOURCE = 'ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
REMOTE = r"""
from pathlib import Path
import hashlib, json, io, sys, numpy as np
from collections import defaultdict

root = Path('/root/autodl-tmp')
runtime = root/('MCP-RL-p04-'+SOURCE[:12])
jobs = root/'MCP-RL-w61-joint/work/w61/pool/jobs'
published = root/'P04-release-20261212-d57/complete'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_bytes())

payload,meta,ordered = {},{},defaultdict(list)
for i,(kind,panel,w,fail,reference) in enumerate(PAIRS,1):
    for side,seed in [('failure',fail),('reference',reference)]:
        ordered[(seed,panel)].append((f'{i}_{side}',kind,w,side))
for (seed,panel), rows in ordered.items():
    tag = f'P04-dev-S7-panel-coupled-{seed}-{panel}'
    run = runtime/'work/p04'/tag
    ticket = jobs/(tag+'.json')
    j=read(ticket)
    assert j['state']=='ended' and j['exit_code']==0 and j['runtime']==str(runtime)
    delivery=read(published/ticket.name)
    assert delivery['ticket_sha256']==digest(ticket)
    assert all(asset['state']=='uploaded' for asset in delivery['assets'])
    r=read(run/'receipt.json')
    assert r['ok'] and r['id']==tag and r['source']==SOURCE and r['stops']['n']==320
    fn=['score/cases.npz','recordings/commands.npz','recordings/native500.npz']
    for k in fn: assert digest(run/k)==r['files'][k],tag
    ids = [w for _,_,w,_ in rows]
    with np.load(run/fn[1]) as a:
        before=['q0','v0','phases','yaw0','vy0','stop','restart']
        sequence=['request','omega','cue','down_N','bias']
        x={k:a[k][ids] for k in before+['first','reason']}
        x.update({k:a[k][:,ids] for k in sequence+['pose','vel']})
        assert int(a['hz'])==50
    with np.load(run/fn[2]) as a:
        assert abs(float(a['dt'])-0.002)<1e-9
        n={k:a[k][:,ids] for k in ['qpos','qvel','fz']}
    with np.load(run/fn[0]) as a:
        for slot,(label,kind,w,side) in enumerate(rows):
            z=int(np.flatnonzero(a['world']==w).item())
            first,stop,go=map(int,(a['first'][z],a['stop'][z],a['restart'][z]))
            assert (first,stop,go)==tuple(int(x[k][slot]) for k in ('first','stop','restart'))
            assert int(a['reason'][z])==int(x['reason'][slot])
            assert 0<stop<go<first
            end=min(600,first+1)*10
            q=n['qpos'][:end,slot];v=n['qvel'][:end,slot];fz=n['fz'][:end,slot]
            assert np.array_equal(q[9::10],x['pose'][:end//10,slot])
            assert np.array_equal(v[9::10],x['vel'][:end//10,slot])
            assert all(np.isfinite(t).all() for t in (q,v,fz))
            speed=np.linalg.norm(v[:,:2],axis=1)
            tail=speed[go*10-101:go*10]; slow=tail[::10]
            assert len(tail)==101 and np.array_equal(slow,speed[9::10][go-11:go])
            if a['full'][z]:
                assert bool((tail<=.05).all())==bool(a['dense_settled'][z])
                assert bool((slow<=.05).all())==bool(a['settled'][z])
            passed=bool(a['exchange_joint'][z])
            if side=='reference':
                assert passed and bool(a['full'][z])
            elif kind=='fall':
                assert a['fall_late'][z] and a['post_switch_count'][z]>0 and not passed
            else:
                assert a['full'][z] and not a['dense_settled'][z] and a['before'][z]
            initial={k:x[k][slot] for k in before}
            cmd={k:x[k][:,slot] for k in sequence}
            hashes={k:hashlib.sha256(u.tobytes()).hexdigest() for k,u in dict(initial,**cmd).items()}
            meta[label]=dict(job=tag,kind=kind,side=side,world=w,seed=seed,panel=panel,source=SOURCE,
                group=str(a['group'][z]),first=first,stop=stop,restart=go,valid_samples=end,
                fall_late=bool(a['fall_late'][z]),strict=passed,reason=int(a['reason'][z]),
                first_exchange_ms=2*(int(a['post_switch_at'][z])+1),post_switch_count=int(a['post_switch_count'][z]),
                speed_max_500=float(tail.max()),speed_max_50=float(slow.max()),
                exceed_count_500=int((tail>.05).sum()),exceed_count_50=int((slow>.05).sum()),
                matrix=r['matrix'],checkpoint=r['checkpoint'],native_video=[p.name for p in run.rglob('*.mp4')],
                input_digest=hashes,files={k:r['files'][k] for k in fn},source_url=[a['url']for a in delivery['assets']])
            payload[label+'_trace']=np.c_[q,v[:,:3],fz]
            payload[label+'_command']=np.column_stack(list(cmd.values()))
            payload[label+'_initial']=np.r_[initial['q0'],initial['v0']]
    del n,x
for i in range(1,len(PAIRS)+1):
    fail,good=f'{i}_failure',f'{i}_reference'
    for k in ['matrix','group','stop','restart','world','panel','input_digest']:
        assert meta[fail][k]==meta[good][k],(i,k)
    for k in ['initial','command']:
        assert np.array_equal(payload[fail+'_'+k],payload[good+'_'+k])
payload['manifest']=np.array(json.dumps(meta,separators=(',',':')))
buf=io.BytesIO()
np.savez_compressed(buf,**payload)
sys.stdout.buffer.write(buf.getvalue())
"""

def main():
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    cmd=('export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=; '
         'exec nice -n 15 ionice -c 3 /root/miniconda3/bin/python -B -')
    source=f'PAIRS={PAIRS!r}\nSOURCE={SOURCE!r}\n'+REMOTE
    raw=sp.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','autodl-d57',cmd],input=source.encode())
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert archive.testzip() is None
    with np.load(io.BytesIO(raw)) as z:
        m=json.loads(z['manifest'].item())
        assert len(m)==2*len(PAIRS)
    (out/'pairs.npz').write_bytes(raw)
    for label,d in sorted(m.items()):
        print(label,d['job'],d['world'],d['first'],d['post_switch_count'],d['speed_max_500'],d['speed_max_50'],d['native_video'])
    print(len(raw),hashlib.sha256(raw).hexdigest())

if __name__=='__main__':
    main()
