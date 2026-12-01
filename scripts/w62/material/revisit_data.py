"""Extract measured robot boundary signals separately from reference-only material labels."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from tm02.s1_material import ReferenceColumns
from w61.material.coupons import conditions
from w62.material.belief import patch, THICKNESS, SCALE, SOLE

ROOT=Path(__file__).resolve().parents[3]
STORE=ROOT/"work/w62/a1-revisit-v1"
SPEC=json.loads((ROOT/"experiments/terrain_memory/w62/material/a1-revisit.json").read_text())
KEY=(60,-7)
DT=.008
PHYS=.0002
CAP=.02*THICKNESS
DELTA=.00001


def read(file):return json.loads(Path(file).read_text())


def write(file,data):
    file=Path(file);file.parent.mkdir(parents=True,exist_ok=True)
    q=file.with_suffix('.pending');q.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');q.replace(file)


def checksum(file):
    with Path(file).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def soft_mask(xy):
    half=np.sqrt(SOLE)/2
    return (xy[...,0]>=.8+half)&(xy[...,0]<=2.2-half)&(abs(xy[...,1])<=.6-half)


def footprint(xyz):
    owners={}
    for leg in np.flatnonzero(soft_mask(xyz[:,:2])):
        for key,area in patch(xyz[leg,:2]):
            if key not in owners or xyz[leg,2]<xyz[owners[key][0],2]:
                owners[key]=(int(leg),area)
    return owners


def reference_probe(law,state,xyz):
    maps=footprint(xyz)
    output=np.full((4,3),np.nan)
    for leg in sorted({v[0] for v in maps.values()}):
        entries=[(k,v[1]) for k,v in maps.items() if v[0]==leg]
        area=np.asarray([v for _,v in entries])
        eq=np.array([state.get(k,(0.,0.,0.,0.)) for k,_ in entries])
        e,q=eq[:,:2],eq[:,2:]
        free=law.step(e,q,np.zeros(len(e)),DT,np.zeros(len(e),bool))[0][:,0]
        def value(depth):
            strain,_,stress,_=law.step(e,q,np.full(len(e),-depth/THICKNESS),DT,np.ones(len(e),bool))
            touched=(-depth/THICKNESS)<=free
            load=np.where(touched,np.maximum(-stress[:,0],0.),0.)
            return float(SCALE*(area@load)),float(np.max(np.abs(strain[touched]),initial=0))
        depth=-xyz[leg,2]
        cap,peak=value(CAP)
        output[leg,1:]=[cap,peak]
        if DELTA<=depth<=CAP-DELTA:
            lo,lmax=value(depth-DELTA);hi,hmax=value(depth+DELTA)
            if max(lmax,hmax)<=.020000000001:output[leg,0]=(hi-lo)/(2*DELTA)
    return output


def FR_clear_spans(result):
    spans=[]
    ordered=result['history']['world_events']
    for i,event in enumerate(ordered):
        if event['type']!='release' or event['leg']!=1:continue
        nxt=next((v for v in ordered[i+1:] if v['type'] in ('load','revisit')),None)
        stop=nxt['time_s'] if nxt else result['query_end_s']
        spans.append(dict(source_id=event['previous_load_event_id'],release_id=event['event_id'],from_s=event['time_s'],
                          to_s=stop,next_load_id=nxt['event_id'] if nxt else None,
                          next_leg=nxt['leg'] if nxt else None))
    return spans


def capture(item):
    path=Path(item["source"]);qpath=path/item["query"];name=item["id"]
    result=read(qpath/'result.json');support=read(path/'support/support-result.json')
    if result['specimen']!=item['material'] or result['case']!=item['case'] or result['history']['gap_class']!=item['gap']:
        raise ValueError(f'Original task identity mismatch: {name}')
    out=STORE/name;out.mkdir(parents=True,exist_ok=True)
    foot=[];forces=[];paths=[];exact={};truth_records={}
    events={r["event_id"]:r for r in result["history"]["world_events"]}
    wanted_ids={p[k] for p in result["history"]["pairs"] for k in ('source_id','release_id','target_id')}
    event_ticks={round(events[k]['time_s']/PHYS):k for k in wanted_ids}
    mask_error=0;clock_error=0.;measured_force_difference=0.
    for directory in (path/'support',qpath):
        mats=sorted(directory.glob('material-*.npz'))
        acts=sorted(directory.glob('actuation-*.npz'))
        if len(mats)!=len(acts):raise ValueError(f'Unequal original physical blocks {directory}')
        for mf,af in zip(mats,acts):
            with np.load(mf) as z: boundary=z['foot']; cells=z['cells']
            with np.load(af) as z: act=z['signal']
            if len(boundary)!=len(act) or len(boundary)%40:raise ValueError(f'Physical sample alignment {mf}')
            clock_error=max(clock_error,float(np.max(np.abs(boundary[:,1]-act[:,0]))))
            feet=boundary[39::40,6:18].reshape(-1,4,3);decl=soft_mask(feet[:,:,:2])
            mask_error+=int(np.sum(decl!=boundary[39::40,2:6].astype(bool)))
            obs=act[39::40,27:37:3].astype(float)
            measured_force_difference=max(measured_force_difference,float(np.max(abs((boundary[39::40,32:42:3]-obs)[decl]),initial=0)))
            foot.append(np.c_[boundary[39::40,1],feet.reshape(-1,12),boundary[39::40,18:30]])
            forces.append(obs)
            low=round(boundary[0,1]/PHYS)
            for tick,eid in event_ticks.items():
                j=tick-low
                if 0<=j<len(boundary):
                    exact[eid]=dict(time_s=float(boundary[j,1]),sole=boundary[j,6:18].reshape(4,3).tolist(),
                            measured_Fz_N=act[j,27:37:3].astype(float).tolist())
            if len(cells):
                times=np.rint(cells[:,0]/PHYS).astype(np.int64)
                tk=(cells[:,1]==KEY[0])&(cells[:,2]==KEY[1])&(times%40==0)
                for row in cells[tk]:
                    it=round(row[0]/DT)-1
                    truth_records[it]=[-THICKNESS*row[3],row[9],row[10],row[7],row[11],row[12]]
            paths.append([str(mf),str(af),len(boundary)])
    measurements=np.concatenate(foot);force=np.concatenate(forces);ns=round(support['physical_s']/DT)
    probes=ns-1+10*np.arange(1,(len(force)-ns)//10+1)
    prior_tick={(i)*40:i for i in probes}
    query_xyz=measurements[:,1:13].reshape(-1,4,3)
    actual=np.full((len(probes),4,3),np.nan)
    family=read(ROOT/'experiments/terrain_memory/w61/material/family-v1.json')
    params,_=conditions(item['material'],family);law=ReferenceColumns(params)
    pos={i:j for j,i in enumerate(probes)}
    for mf,_,_ in paths:
        with np.load(mf) as z: c=z['cells']
        if not len(c):continue
        ticks=np.rint(c[:,0]/PHYS).astype(np.int64)
        start,end=int(ticks[0]),int(ticks[-1])
        for tick,idx in prior_tick.items():
            if start<=tick<=end:
                left,right=np.searchsorted(ticks,[tick,tick+1])
                snapshot=c[left:right]
                state={(int(row[1]),int(row[2])):row[3:7] for row in snapshot}
                actual[pos[idx]]=reference_probe(law,state,query_xyz[idx])
    trued=np.full((len(force),6),np.nan)
    for idx,v in truth_records.items():trued[idx]=v
    pairs=[dict(pair,source_event=events[pair['source_id']],release_event=events[pair['release_id']],
                reload_event=events[pair['target_id']],source_measurement=exact[pair['source_id']],
                release_measurement=exact[pair['release_id']],reload_measurement=exact[pair['target_id']]) for pair in result['history']['pairs']]
    spans=FR_clear_spans(result)
    np.savez_compressed(out/'observations.npz',t=measurements[:,0],xyz=query_xyz,velocity=measurements[:,13:25].reshape(-1,4,3),Fz=force)
    np.savez_compressed(out/'diagnostics.npz',target_free_depth=trued[:,0],target_loaded=trued[:,1],target_owner=trued[:,2],
         target_raw_sigma11_MPa=trued[:,3],target_last_area=trued[:,4],target_last_normal_N=trued[:,5],probe_rows=probes,
         ref_tangent_N_per_m=actual[:,:,0],ref_cap_N=actual[:,:,1],ref_max_principal=actual[:,:,2])
    metrics={k:result[k] for k in ('reason','route_returned','progress_m','home_error_m','absolute_work_J','slip_m','max_vertical_force_N','force_tracking_MAE_N','query_steps','completed_query_window','success')}
    write(out/'source.json',dict(window=item,query_result_sha256=checksum(qpath/'result.json'),support_result_sha256=checksum(path/'support/support-result.json'),
        legal_observation_sha256=checksum(out/'observations.npz'),reference_only_sha256=checksum(out/'diagnostics.npz'),support_frames=ns,query_frames=len(force)-ns,
        physical_timestep_s=PHYS,model_timestep_s=DT,overlap_evaluator='Unchanged recorded FootprintEvents in each result.json',history={k:result['history'][k] for k in ('target_key','gap_class','source_opportunities','released_pairs','matches')},
        pairs=pairs,FR_release_spans=spans,qualifiers=metrics,source_files=paths,clock_max_error_s=clock_error,geometric_strip_mask_disagreements=mask_error,
        soft_ground_force_vs_measured_max_roundoff_N=measured_force_difference,
        label_permissions='Remote true E/q, diagnostic specimen coefficients and true stress feed only reference_probe and labels. Fitted estimators read only observations.npz and fixed common protocol.'))
    print(name,ns,len(force)-ns,len(pairs),len(spans),mask_error,clock_error,flush=True)


if __name__=='__main__':
    for specimen in SPEC['windows']:capture(specimen)

