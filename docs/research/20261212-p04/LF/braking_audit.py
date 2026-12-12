"""Reproduce the pre-release stillness of the 24 closed P04 short-brake branches. No control writes."""
import hashlib,json,csv,subprocess
from pathlib import Path
def calc():
    import numpy as np
    root=Path('/root/autodl-tmp/MCP-RL-p04-106940d4227a/work/p04')
    rows=[];signal={}
    def suffix_ms(ok):
        bad=np.flatnonzero(~ok)
        count=len(ok) if not len(bad) else len(ok)-1-int(bad[-1])
        return max(0,2*(count-1))
    for i in range(12):
        folder=root/f'P04-dev-DR-{i:02d}';rd=json.loads((folder/'result.json').read_bytes())
        assert rd['pair_verified'] and rd['prefix_verified'] and rd['physical_effect_verified']
        assert rd['status']=='complete' and len(rd['rows'])==2
        for tag in ('pd9','student'):
            k=f'short_brake-ppo_{tag}_prep'
            rb=rd['rows'][k];path=folder/k/'signals.npz'
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert rb['clock_sha256']==digest and rb['duration']=='short_brake'
            a,b=rb['window'];n=b-a
            with np.load(path,allow_pickle=False)as z:
                tr=z['trace'][:n];omega=z['omega'][:n]
                assert str(z['trace_fields']).split()[3:12]==['x','y','z','vx','vy','yaw','ref_vx','ref_vy','ref_wz']
            assert n==250 and np.array_equal(tr[:,0],np.arange(a,b)) and np.all(tr[:,2])
            speed=np.linalg.norm(tr[:,6:8],axis=1)
            ref=np.linalg.norm(tr[:,9:11],axis=1)
            rate=np.linalg.norm(omega,axis=1)
            eligible=(ref<=.05)&(abs(tr[:,11])<=.35)
            valid=(speed<=.05)&(rate<=.35)
            drift=np.linalg.norm(tr[:,3:5]-tr[0,3:5],axis=1)
            assert bool(eligible[-101:].all())==rb['strict_brake_eligible']
            assert bool(valid[-101:].all())==rb['still200']
            assert abs(float(drift.max())-rb['hold_peak_drift_m'])<1.e-10
            assert rb['success']==rb['restart']
            row=dict(case=f'DR-{i:02d}',method=tag,start_tick=a,release_tick=b,restart=rb['restart'],
                hold_violation=rb['hold_violation'],ref_eligible_200ms=rb['strict_brake_eligible'],
                still200=rb['still200'],last_tick_ok=bool(valid[-1]),any_hold_tick_ok=bool(valid.any()),
                reference_suffix_ms=suffix_ms(eligible),observed_suffix_ms=suffix_ms(valid),
                last_speed_m_s=float(speed[-1]),ref_max_last200_m_s=float(ref[-101:].max()),
                speed_max_last200_m_s=float(speed[-101:].max()),omega_max_last200_rad_s=float(rate[-101:].max()),
                hold_peak_drift_mm=1000*float(drift.max()),lift_ms=rb['first_lift_ms'],
                directed_progress_m=rb['directed_progress_m'],peak_force_N=rb['peak_force_N'],
                slip_mm=1000*rb['slip_m'],work_J=rb['work_J'],source_sha256=digest)
            rows.append(row)
            if i in (8,9):
                signal[f'{i:02d}-{tag}']=[dict(relative_ms=(a+j-b)*2,speed=float(v),ref=float(ref[j]),
                      rate=float(rate[j]),drift_mm=1000*float(drift[j])) for j,v in enumerate(speed)]
    return rows,signal
if globals().get('ON_D57'):
    print(json.dumps(calc(),allow_nan=False))
elif __name__=='__main__':
    f=Path(__file__)
    cmd="cd /root/autodl-tmp; export CUDA_VISIBLE_DEVICES='' CODEX_HOOK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 16 MCP-RL-p04-25b5b6a178ed/work/envs/d57/bin/python -B -"
    rows,s=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=b'ON_D57=True\n'+f.read_bytes()))
    for name,table in [('短制动24支.csv',rows),('制动速度08与09.csv',[dict(run=k,**r)for k,rr in s.items()for r in rr])]:
        with f.with_name(name).open('w',newline='',encoding='utf-8-sig')as g:
            w=csv.DictWriter(g,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    for k in ['restart','hold_violation','ref_eligible_200ms','still200','last_tick_ok','any_hold_tick_ok']:
        print(k,sum(r[k]for r in rows))
    for k in ['reference_suffix_ms','observed_suffix_ms','ref_max_last200_m_s','omega_max_last200_rad_s','last_speed_m_s','hold_peak_drift_mm']:
        a=[r[k]for r in rows];print(k,min(a),max(a))
    print([(r['case'],r['method'],r['last_speed_m_s'])for r in rows if not r['last_tick_ok']])
