"""Independent read-only check of the matched J6A anchor decisions. No issuance or score edits."""
from pathlib import Path
import hashlib,json,csv,subprocess
def extract():
    import numpy as np
    root=Path('/root/autodl-tmp')
    def folder(rev,job):return root/f'MCP-RL-p04-{rev}'/'work/p04'/('P04-dev-'+job)
    def state(p):
        rc=p/'result.json';r=json.loads(rc.read_bytes())
        sig=p/'signals.npz'
        assert r['clock_sha256']==hashlib.sha256(sig.read_bytes()).hexdigest()
        with np.load(sig)as data:f=data['raw_fz'];u=data['applied_ctrl']
        assert len(f)==r['steps']
        return r,f,u,hashlib.sha256(rc.read_bytes()).hexdigest()
    def compute(label,arm,p,current,ref):
        r,f,u,receipt=current
        b,h,v,_=ref
        assert b['window']==r['window']
        off=r['window'][1]-r['window'][0]
        valid=bool(r['completed']and r['port_verified']and not r['hard']['bad_ticks']and not r.get('prewrite_refusal'))
        a=r.get('adaptive') or {}
        row=dict(parent=label,arm=arm,duration=r['duration'],original_success=r['success'],stop=r.get('stop'),
                 full=valid,steps=len(f),load=a.get('load_changes'),brake=a.get('braking'),
                 same_commands=bool(np.array_equal(u,v)),same_fz=bool(np.array_equal(f,h)),
                 signal=r['clock_sha256'],receipt=receipt,source=str(p))
        if valid:
            assert len(u)==off+2000 and len(f)==10*len(u)
            y=f[10*off:];window=np.cumsum(np.vstack([np.zeros((1,4)),y]),axis=0,dtype=np.float64)
            diff=np.flatnonzero(np.any(u!=v,axis=1))
            if len(diff):assert np.array_equal(f[:10*diff[0]],h[:10*diff[0]])
            parts=[]
            for file in sorted(p.glob('actuation-*.npz')):
                with np.load(file)as z:parts.append(z['signal'].astype('d'))
            samples=np.concatenate(parts)
            assert np.array_equal(samples[:,27:37:3],f.astype('f'))
            energy=float(np.abs(samples[:,1:13]*samples[:,13:25]).sum()*.0002)
            assert abs(energy-r['work_J'])<.0002
            dist=float(r['directed_progress_m'])
            row.update(peak_N=float(f.max()),post_20ms_Ns=float((window[100:]-window[:-100]).max()*.0002),
               post_all_Ns=float(y.sum()*.0002),slip_mm=1000*r['slip_m'],absolute_J=energy,
               post_Jpm=float(np.abs(samples[off*10:,1:13]*samples[off*10:,13:25]).sum()*.0002/dist)if dist>0 else None,
               distance_m=dist,confirm4_ms=(r['clock_audit'].get('fourth') or {}).get('confirmed_ms'),
               first_command_ms=int(diff[0]-off)*2 if len(diff)else None)
        return row
    result=[]
    for i in ('05','49','92'):
        target=folder('50cabffeebd2','J6A-'+i)
        for card in ('short_brake','hidden_hold'):
            d={'05':folder('20933f08877e','J6-panel-05'),'49':folder('3612c374f0e4','J6-rest-49'),'92':target}[i]
            p=d/(card+('-base'if i=='92'else'-later'));s=state(p)
            result.append(compute(i,'base',p,s,s))
            arms=['transition']
            if i=='49':arms+=['continuous','no_transfer','no_brake','no_cost','no_network_gain']
            if i=='92':arms+=['continuous']
            for arm in arms:
                q=target/(card+'-'+arm);t=state(q)
                row=compute(i,arm,q,t,s)
                if i=='49' and arm=='transition':assert row['same_commands']and row['same_fz'] and not row['load'] and not row['brake']
                result.append(row)
    return result
if globals().get('REMOTE_ONLY'):print(json.dumps(extract(),allow_nan=False))
elif __name__=='__main__':
    script=Path(__file__)
    cmd="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; nice -n 16 /root/autodl-tmp/MCP-RL-p04-50cabffeebd2/work/envs/d57/bin/python -B -"
    rows=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=b'REMOTE_ONLY=True\n'+script.read_bytes()))
    output=script.resolve().parents[2]/'results/terrain_memory/p06/landing/selected-adaptive.csv'
    with output.open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in rows for k in v)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for t in rows:
        print(t['parent'],t['duration'],t['arm'],t['stop']or [round(t[k],4)for k in ('peak_N','post_20ms_Ns','slip_mm','absolute_J','post_Jpm')])
