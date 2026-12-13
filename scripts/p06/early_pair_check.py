"""PC check of the four early interventions against both references. Read-only D57 access."""
import csv,hashlib,json,subprocess
from pathlib import Path
def analyze():
    import numpy as np
    root=Path('/root/autodl-tmp')
    def branch(rev,job,card,arm):
        return root/f'MCP-RL-p04-{rev}'/'work/p04'/('P04-dev-'+job)/(card+'-'+arm)
    def load(p):
        q=p/'result.json';r=json.loads(q.read_bytes())
        assert r['completed'] and r['success'] and r['port_verified'] and not r['hard']['bad_ticks']
        f=p/'signals.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['clock_sha256']
        with np.load(f)as z:raw=z['raw_fz'];ctrl=z['applied_ctrl'];tr=z['trace']
        off=r['window'][1]-r['window'][0]
        assert len(ctrl)==len(tr)==2000+off and len(raw)==r['steps']==len(ctrl)*10
        arr=[]
        for a in sorted(p.glob('actuation-*.npz')):
            with np.load(a)as z:arr.append(z['signal'].astype('d'))
        a=np.concatenate(arr)
        assert np.array_equal(raw.astype('f'),a[:,27:37:3])
        w=np.abs(a[:,1:13]*a[:,13:25]).sum(1)*.0002
        assert abs(float(w.sum())-r['work_J'])<.0002
        post=raw[10*off:];integ=np.cumsum(np.vstack([np.zeros((1,4)),post]),axis=0)
        peak=int(raw.argmax()//4)
        dist=r['directed_progress_m']
        assert r['clock_audit']['fourth']['confirmed_ms'] is not None
        result=dict(full_peak_N=float(raw.max()),peak_at_ms=(peak+1)/5.-off*2,
            post_peak_N=float(post.max()),post_impulse20_Ns=float((integ[100:]-integ[:-100]).max())*.0002,
            post_sum_Ns=float(integ[-1].sum())*.0002,slip_mm=1000*r['slip_m'],work_J=float(w.sum()),
            post_J_per_m=float(w[10*off:].sum())/dist,progress_m=dist,confirm4_ms=r['clock_audit']['fourth']['confirmed_ms'],
            longest4_ms=r['clock_audit']['fourth']['peak_interval_ms'],source=str(p),result_sha=hashlib.sha256(q.read_bytes()).hexdigest(),
            signals_sha=r['clock_sha256'])
        return r,raw,ctrl,tr,result
    output=[]
    for i in ('05','49'):
        for card in ('short_brake','hidden_hold'):
            src={'05':('20933f08877e','J6-panel-05'),'49':('3612c374f0e4','J6-rest-49')}[i]
            control=load(branch(*src,card,'later'))
            fixed=load(branch('f29777866d3d','J6I-r1-'+i,card,'blind'))
            adaptive=load(branch('b250c5a01e46','J6A-early-'+i,card,'early'))
            assert adaptive[4]['peak_at_ms']<0
            for tag,(r,f,u,t,info) in [('base',control),('early_constant',fixed),('early_adaptive',adaptive)]:
                assert r['window']==control[0]['window']
                off=r['window'][1]-r['window'][0]
                assert np.array_equal(f[:10*off],control[1][:10*off])
                assert np.array_equal(u[:off],control[2][:off])and np.array_equal(t[:off],control[3][:off])
                ids=np.flatnonzero((u!=fixed[2]).any(1))
                if tag=='early_adaptive':
                    assert len(ids)>0 and np.array_equal(f[:10*ids[0]],fixed[1][:10*ids[0]])
                output.append(dict(parent=i,card=card,arm=tag,first_changed_vs_early_constant_ms=2*(int(ids[0])-off) if len(ids)else None,**info))
    return output
if globals().get('REMOTE_ONLY'):print(json.dumps(analyze(),allow_nan=False))
elif __name__=='__main__':
    me=Path(__file__).resolve()
    cmd="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; nice -n 16 /root/autodl-tmp/MCP-RL-p04-b250c5a01e46/work/envs/d57/bin/python -B -"
    rows=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=b'REMOTE_ONLY=True\n'+me.read_bytes()))
    dest=me.parents[2]/'results/terrain_memory/p06/landing/early-pairs.csv'
    with dest.open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    for j in range(0,12,3):
        base,fx,ad=rows[j:j+3]
        print(ad['parent'],ad['card'],ad['peak_at_ms'],ad['first_changed_vs_early_constant_ms'],
              [round(ad[k]-fx[k],4)for k in ('post_peak_N','post_impulse20_Ns','slip_mm','work_J','post_J_per_m','progress_m','confirm4_ms')])
