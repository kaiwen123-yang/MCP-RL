"""Follow the same P3 position past 4 seconds. No new physics or retries."""
import csv,os,itertools
import numpy as np
from pathlib import Path
from p02x.resident import ROOT,POOL,put,head,read,FLAGS
from p02x.ladder import sha
from p04.native_precision_review import SOURCES,ARMS,CARDS
from p04.material_pulses import write_csv
OUT=ROOT/'work/p04/P04-dev-P3-late'
def summarize(r):
    return [float(x) for x in np.percentile(r,[0,25,50,75,100])] if len(r) else None
def main():
    assert os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0'
    ticket=read(POOL/'jobs/P04-dev-P3U-review.json')
    assert ticket['state']=='ended' and not ticket['exit_code']
    meta=Path(ticket['runtime'])/'work/p04/P04-dev-P3U-review/summary.json'
    original=read(meta)
    assert original['issued_positions']==48 and not original['issues']
    index={(r['parent'],r['armcard']):r for r in original['rows']}
    rows=[];spectra=[];episodes=[]
    OUT.mkdir(exist_ok=False)
    for key,s in index.items():
        i,name=key
        d=SOURCES[s['physical_group']]/f'parent-{i:02d}'/name
        rec=read(d/'result.json')
        p=read(d.parent/'parent.json')
        assert sha(d/'signals.npz')==rec['clock_sha256']
        with np.load(d/'signals.npz') as z:
            tr=z['trace'];fz=z['raw_fz'];rpy=z['rpy'];omega=z['omega'];mask=z['material_soft']
        a,b=rec['window'];cut=b-a
        assert len(fz)==rec['steps'] and cut==500
        usable=min(len(fz)//10,len(tr))
        t=(np.arange(usable)-cut)*.002
        sign=p['spec']['yaw_sign']
        row=dict(parent=i,case=name,arm=s['arm'],card=s['duration'],revision=s['physical_group'],steps=len(fz),
            closed_s=round((len(fz)-cut*10)/5000,5),pass_full=s['success'],complete=s['completed'],termination=s['stop'] or 'completed')
        for label,n in (('four',2000),('end',3750)):
            row[label+'_observed']=usable>=cut+n
            if usable<cut+n:continue
            end=cut+n-1;start=end-100
            # Last 101 samples span 200 ms exactly. World goal is signed Y.
            err=np.rad2deg(np.arctan2(np.sin(rpy[start:end+1,2]-sign*np.pi/2),np.cos(rpy[start:end+1,2]-sign*np.pi/2)))
            row[label+'_yaw_settled']=bool((np.abs(err)<=10.).all() and (abs(omega[start:end+1,2])<=.2).all())
            row[label+'_target_m']=float(sign*(tr[end,4]-tr[cut,4]))
            row[label+'_lateral_m']=float(abs(tr[end,3]-tr[cut,3]))
            row[label+'_error_deg']=float(err[-1]);row[label+'_height_m']=float(tr[end,5])
            row[label+'_forward_mean_m_s']=float(sign*tr[start:end+1,7].mean())
            ref=s['fixed4' if label=='four' else 'full']
            assert abs(row[label+'_target_m']-ref['net_target_m'])<1e-9
        if rec['stop']=='physical_fall/nonfoot' or (rec['completed'] and not rec['success']):
            for j in range(cut,usable,50):
                e=min(usable,j+50);sel=slice(j*10,e*10)
                means=fz[sel].mean(0)
                episodes.append(dict(parent=i,case=name,ms_from_release=2*(j-cut),window_ms=2*(e-j),
                    z_m=tr[j,5],vx=tr[j,6],vy=tr[j,7],signed_y_m=sign*(tr[j,4]-tr[cut,4]),
                    roll_deg=np.degrees(rpy[j,0]),pitch_deg=np.degrees(rpy[j,1]),yaw_deg=np.degrees(rpy[j,2]),
                    FL=means[0],FR=means[1],RL=means[2],RR=means[3],fraction_all_soft=mask[sel].all(1).mean()))
        rows.append(row)
    assert len(rows)==48
    write_csv(OUT/'positions.csv',[{k:r.get(k,'') for k in dict.fromkeys(k for s in rows for k in s)} for r in rows])
    if episodes:write_csv(OUT/'late.csv',episodes)
    arms={};comparisons={}
    for arm in ARMS:
        group=[r for r in rows if r['arm']==arm]
        complete=[r for r in group if r['complete']]
        near=[r for r in group if r['four_observed'] and r['four_yaw_settled']]
        assert len(group)==16
        arms[arm]=dict(n=16,full=len(complete),passed=sum(bool(r['pass_full']) for r in group),
           covered4=sum(r['four_observed'] for r in group),settled4=len(near),
           settled4_but_later_stopped=sum(not r['complete'] for r in near),
           settled4_but_failed_final=sum(not r['pass_full'] for r in near),
           median_and_quartiles_m=summarize([r['end_target_m'] for r in complete]),
           terminal_abs_yaw_deg=summarize([abs(r['end_error_deg']) for r in complete]))
        if arm=='guard':continue
        pairs=[(index[i,card+'-guard'],index[i,card+'-'+arm]) for i,card in itertools.product(range(8),CARDS)]
        common=[(a,b) for a,b in pairs if a['completed'] and b['completed']]
        diffs=[b['full']['net_target_m']-a['full']['net_target_m'] for a,b in common]
        effects=[z for z in original['paired_holds'] if z['arm']==arm]
        comparisons[arm]=dict(n=16,completed_pairs=len(common),target_delta_m=summarize(diffs),
            passed_both=sum(bool(a['success'] and b['success']) for a,b in pairs),
            guard_only=sum(bool(a['success'] and not b['success'])for a,b in pairs),
            alternative_only=sum(bool(b['success'] and not a['success'])for a,b in pairs),
            divergence={k:dict(available=sum(bool(r.get(k)) for r in effects),
                  different=sum(int(r[k]['first_ms']!=None) for r in effects if r.get(k)),
                  first_ms=summarize([r[k]['first_ms'] for r in effects if r.get(k) and r[k]['first_ms']!=None]))
                   for k in ('contact','first_force','u','fz','pose')})
    put(OUT/'summary.json',dict(id=OUT.name,source=head(),input_sha256=sha(meta),arms=arms,comparisons=comparisons,
        scope='Last verified attempt for each original position. 4 s endpoint at 3998 ms, late endpoint at 7498 ms. Early orientation alone is diagnostic. Quantiles are min, Q1, median, Q3, max on observed positions.',
        files={f.name:sha(f) for f in OUT.iterdir()},physics_steps=0,**FLAGS))
    print(arms,comparisons)
if __name__=='__main__':main()
