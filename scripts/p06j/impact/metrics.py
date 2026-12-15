"""Raw unilateral peak and confirmation metrics. Never censor full-trace peaks."""
from pathlib import Path
import numpy as np
from p04.native_review import read,check,sha,packet
from p04 import closed_native as cl
from p06j.audit import readback

def profile(path):
    rec=read(path/'result.json')
    check(rec['clock_sha256']==sha(path/'signals.npz'),'sensor digest')
    a,b=rec['window'];off=(b-a)*10
    with np.load(path/'signals.npz') as z:
        fz=z['raw_fz'];soft=z['material_soft'];u=z['applied_ctrl']
    n=len(fz)
    r=dict(source=str(path),receipt=sha(path/'result.json'),signal=rec['clock_sha256'],
        completed=rec['completed'],success=rec['success'],stop=rec['stop'],failure=rec.get('failure_class'),
        steps=n,observed_after_ms=(n-off)*.2,fourth=rec['clock_audit']['fourth'],
        lifts=len(rec['clock_audit']['post_lifts']),confirmed=rec['clock_audit']['confirmed'],
        strict_refusal=rec.get('prewrite_refusal'),edits=rec.get('impact'),hard=rec['hard'],port=rec['port_verified'],
        cache_hits=rec['online'].get('cache_hits',0),new_forwards=rec['online'].get('new_forwards',rec['online']['ticks']),
        shift_count=rec['late_count'],still=rec['still200'] if 'still200' in rec else None,
        **{k:rec.get(k) for k in ('work_J','slip_m','directed_progress_m')})
    if not n:return r
    act,=packet(path,'actuation-*.npz',['signal'])
    check(np.array_equal(fz.astype('f4'),act[:,27:37:3]),'plant force')
    k,foot=np.unravel_index(fz.argmax(),fz.shape);peak=fz[k,foot]
    check(abs(float(rec['peak_force_N'])-peak)<1e-8,'raw maximum')
    times=np.arange(n)+1
    r.update(peak_N=peak,peak_after_release_ms=(k+1-off)*.2,peak_foot=['FL','FR','RL','RR'][foot],
        peak_soft=bool(soft[k,foot]),peak_tick=int(k),v_before_m_s=act[max(k-2,0),37+foot*3:40+foot*3],
        peak_p999_N=np.percentile(fz.max(axis=1),99.9),above400_ms=(fz.max(axis=1)>400).sum()*.2,
        max_4ms_average_N=float(np.max([np.convolve(z,np.ones(20)/20,'valid').max() for z in fz.T])) if n>=20 else None,
        impulse_near_peak_Ns=float(fz[max(0,k-10):min(k+10,n),foot].sum()*.0002),
        pre_peak_N=fz[:off].max(),post_peak_N=fz[off:].max() if n>off else None,
        max_rigid_N=np.max(fz[~soft],initial=0.),max_soft_N=np.max(fz[soft],initial=0.))
    return r

def contrast(base,trial,prior,row):
    r=read(trial/'result.json');s=read(base/'result.json')
    check(r['window']==s['window'],'original release schedule')
    with np.load(base.parent/'history.npz') as x,np.load(trial.parent/'history.npz') as y:
        check(np.array_equal(x['control'][:,:-1],y['control'][:,:-1]),'history or entry drift')
    a,b=r['window']
    n=min(s['steps'],r['steps'])//10
    start=r['impact']['first_tick']
    cut=n if start is None else min(n,start-a)
    proof=cl.compare(base,trial,cut)
    check(proof['passed'],'pre-intervention prefix')
    with np.load(base/'signals.npz') as x,np.load(trial/'signals.npz') as y:
        check(np.array_equal(x['raw_fz'][:cut*10],y['raw_fz'][:cut*10]),'load history')
    diff=proof['observed_differences']
    valid=all(z['completed'] and z['port'] and z['hard'] and not z['hard']['bad_ticks'] for z in (prior,row))
    f0=prior['fourth'];f1=row['fourth']
    report=dict(prefix_ticks=cut,edit_ms=2*(start-b) if start is not None else None,
        cmd_after_onset_ms=diff['applied_ctrl']['first_ms'],grf_after_onset_ms=diff['raw_fz']['first_ms'],
        common_valid=valid,original_pass=prior['success'],candidate_pass=row['success'],
        fourth_confirmed=bool(f1 and f1['confirmed_ms'] is not None),same_fourth=bool(f0 and f1 and f0==f1))
    if valid:
        for key in ('peak_N','peak_p999_N','max_4ms_average_N','work_J','slip_m','directed_progress_m'):
            report['delta_'+key]=row[key]-prior[key]
        report['peak_drop_pct']=100*(1-row['peak_N']/prior['peak_N'])
        report['joint_lower']=bool(report['fourth_confirmed'] and prior['success'] and row['success'] and report['delta_peak_N']<0)
    return report
