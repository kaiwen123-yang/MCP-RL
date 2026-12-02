"""Common-exposure four-arm D comparisons from the unmodified 5 kHz plant streams."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from w62.d_measure import distribution,physical_columns
from w62.motion.world import save

JOBS=Path('work/w63/jobs')
FROZEN=Path('/root/autodl-tmp/MCP-RL-w62-control/work/w62/d-science/measured')
ARMS=('base','queue','transient','both')


def impact(t,end,force,through):
    use=end<=through+1.e-8
    t,end,fz=t[use],end[use],force[use]
    events=[];counts=0
    for leg in range(4):
        on=np.flatnonzero((fz[1:,leg]>1.)&(fz[:-1,leg]<=1.))+1
        counts+=len(on)
        for i in on:
            j=int(np.searchsorted(t,t[i]+.020-1.e-8))
            if j<=i or end[j-1]<t[i]+.020-1.e-8:continue
            x=fz[i:j,leg];peak=float(np.max(x));p=int(np.argmax(x))
            events.append(dict(leg=leg,onset_s=float(t[i]),peak_N=peak,
                impulse_Ns=float(x@(end[i:j]-t[i:j])),rise_to_peak_s=float(end[i+p]-t[i]),
                video_PTS_s=float(t[i])))
    return dict(clock_s=through,samples=len(t),all_onsets=counts,full_windows=len(events),
        peak_N=distribution([e['peak_N'] for e in events]),
        impulse_Ns=distribution([e['impulse_Ns'] for e in events]),
        rise_to_peak_s=distribution([e['rise_to_peak_s'] for e in events]),events=events)


def windows(meta,raw,clocks):
    rows=[];proof=[]
    columns=physical_columns(meta)
    for f in meta['chunks']:
        if f['stream']!='physical':continue
        file=raw/Path(f['path']).name
        if not file.exists():return None
        with file.open('rb') as stream:dig=hashlib.file_digest(stream,'sha256').hexdigest()
        if dig!=f['sha256']:raise ValueError(f'Physical digest mismatch {file}')
        with np.load(file) as z:
            rows.append(z['physical'][:,columns['t']+columns['end']+columns['fz']])
        proof.append([file.name,dig,f['samples']])
    a=np.vstack(rows) if rows else np.empty((0,6))
    return dict(source_phys=proof,windows={key:impact(a[:,0],a[:,1],a[:,2:],n) for key,n in clocks.items()})


def application_alignment(raw, through):
    chunks=[]
    for file in sorted((raw/'w55-f').glob('control-*.npz')):
        with np.load(file) as z:
            if 'w63_observation_time' not in z: return None
            fields=('w63_observation_time','w63_application_time','w63_row_state_time',
                    'w63_observed_q','w63_predicted_q','w63_observed_v','w63_predicted_v',
                    'w63_measured_contact','observed_contact')
            chunks.append({key:z[key] for key in fields})
    if not chunks:return None
    vals={key:np.concatenate([r[key] for r in chunks]) for key in fields}
    obs=vals['w63_observation_time'];app=vals['w63_application_time']
    order=np.searchsorted(obs,app-1e-7)
    valid=np.flatnonzero((order<len(obs))&(app<=through+1e-8))
    valid=valid[abs(obs[order[valid]]-app[valid])<1e-7]
    at=order[valid]
    if not len(valid):return dict(exact_pairs=0)
    q=vals['w63_predicted_q'][valid]-vals['w63_observed_q'][at]
    v=vals['w63_predicted_v'][valid]-vals['w63_observed_v'][at]
    onset=app[valid]-obs[valid]>1e-5
    def subset(mask):
        if not np.any(mask):return dict(n=0)
        return dict(n=int(sum(mask)),joint_q_RMS_rad=float(np.sqrt(np.mean(q[mask,7:]**2))),
            base_xyz_RMS_m=float(np.sqrt(np.mean(q[mask,:3]**2))),joint_v_RMS_rad_s=float(np.sqrt(np.mean(v[mask,6:]**2))),
            base_v_RMS_m_s=float(np.sqrt(np.mean(v[mask,:3]**2))),
            predicted_row_state_time_aligned_frac=float(np.mean(abs(vals['w63_row_state_time'][valid[mask]]-app[valid[mask]])<1e-8)),
            contact_mode_disagreement_fraction=float(np.mean(vals['observed_contact'][valid[mask]]!=vals['w63_measured_contact'][at[mask]])))
    return dict(exact_pairs=len(valid),delayed=subset(onset),zero_delay=subset(~onset),
                future_record_used_for='offline measurement only')


def run(dist,case):
    sal=[]
    for arm in ARMS:
        prefix='d' if arm=='base' and dist not in ('delay-only','bias-only') else 'd2'
        ident=f'{prefix}-{arm}-{dist}-{case.lower()}-e30'
        f=JOBS/ident/'receipt.json'
        if not f.is_file():
            sal.append(dict(id=ident,arm=arm,status='registered_missing_native_receipt'))
            continue
        ticket=json.loads(f.read_text());result=Path(ticket.get('native_result') or ticket['original'])
        meta=json.loads(result.read_text());raw=result.parent.parent/'raw'/meta['attempt']
        sal.append(dict(id=ident,arm=arm,status=meta['stage_status'],reason=meta.get('reason'),clock_s=meta['simulation_s'],
                        score=meta.get('qualification'),raw=raw,meta=meta,result=str(result),reused=prefix=='d'))
    clocks=[r['clock_s'] for r in sal if 'clock_s' in r and r['clock_s']>0]
    common=min(clocks) if len(clocks)==4 else None
    for r in sal:
        if 'meta' not in r:continue
        raw=r.pop('raw');meta=r.pop('meta');clock=r['clock_s']
        if not clock:continue
        times=dict(full=clock)
        if common is not None:times['common']=common
        measurement=windows(meta,raw,times)
        if measurement is None and r['reused']:
            # W62 raw can be retained outside this host. Actual matching cached
            # windows remain usable; do not backfill a new common cutoff or a missing impulse.
            prior=FROZEN/meta['attempt']/'windows.json'
            cache=json.loads(prior.read_text())['windows'] if prior.is_file() else {}
            cached={k:cache.get(f'{t:.6f}',{}).get('contact',{}).get('impact') for k,t in times.items()}
            measurement=dict(w62_cached_contact_window=cached,new_onset_impulses=None,
                             status='original_5kHz_chunk_unavailable_on_D57',original=str(raw))
        r['impact']=measurement
    name=f'd-impact-{dist}-{case.lower()}'
    result=dict(id=name,case=case,disturbance=dist,logical_arms=4,common_exposure_s=common,arms=sal,
                physics_steps=0,used=0,status='completed',time_axis='absolute simulated episode time; source for video overlay')
    save(JOBS/name/'receipt.json',result)


def clock_matrix():
    from w63.cd_jobs import CASES,DISTURBANCES,METHODS
    records=[]
    for disturbance in DISTURBANCES:
        for case in CASES:
            cells=[]
            for method in METHODS:
                legacy=method=='base' and disturbance not in ('delay-only','bias-only')
                job=f"{'d' if legacy else 'd2'}-{method}-{disturbance}-{case.lower()}-e30"
                p=JOBS/job/'receipt.json'
                rec=dict(cell=job,status='unrun_or_interrupted')
                if p.exists():
                    data=json.loads(p.read_text())
                    rec.update(status=data['status'],clock=data.get('physical_s'))
                    if legacy:
                        rec['status']='frozen_comparator_has_no_W63_prediction_channels'
                        old=json.loads(Path(data['original']).read_text());rec['clock']=old['simulation_s']
                    elif data.get('raw'):rec['raw_path']=data['raw']
                cells.append(rec)
            available=[r['clock'] for r in cells if r.get('clock') is not None]
            common=min(available) if len(available)==4 else None
            for c in cells:
                if 'raw_path' in c:
                    c['full']=application_alignment(Path(c['raw_path']),c['clock'])
                    if common is not None:
                        c['common']=c['full'] if abs(common-c['clock'])<1e-8 else application_alignment(Path(c['raw_path']),common)
            records.append(dict(disturbance=disturbance,case=case,common_s=common,cells=cells))
    id='d-application-clock-matrix'
    save(JOBS/id/'receipt.json',dict(id=id,status='completed',physics_steps=0,records=records))


if __name__=='__main__':
    if sys.argv[1:] == ['clock-matrix']:clock_matrix()
    else:run(*sys.argv[1:])
