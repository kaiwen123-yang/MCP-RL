"""Frozen physical follow-up to the measured FR flight; preserve all intervening loads and original scores."""
import hashlib
import json
from pathlib import Path

import numpy as np
from w62.material.revisit_data import soft_mask
from w63.ab_native import blocks,overlap,runs
from w63.ab_target import SOLE
from w63.fr_release_replay import OUT,ROOT,DT,read

def one(row):
    result_path=ROOT/row['path'];folder=result_path.parent; r=read(result_path)
    early=row['first_later_continuous_geometric_clearance_s']
    cutoff=early+.04 # first instant one causally knows the 40ms criterion
    rects=r['registered_target']['rectangles'];first_other=None;first_target=None
    first_sustained=None;longest_span=0.;best_before=0.;best_after=0.;span_start=None;last=None
    source_state_delta=[];samples=0
    for ticks,xyz,normal in blocks(folder):
        clock=ticks*DT;take=clock>=early-1e-7
        if not take.any():continue
        ticks=ticks[take];clock=clock[take];xyz=xyz[take];normal=normal[take]
        if last is not None and ticks[0]!=last+1:raise ValueError(f'Nonconsecutive clock {folder}')
        last=ticks[-1];samples+=len(ticks)
        on=soft_mask(xyz[:,:,:2])&(normal>=1.)
        area=np.zeros_like(on,dtype=float)
        for foot in range(4):
            active=on[:,foot]
            if active.any():area[active,foot]=overlap(xyz[active,foot,:2],rects)/SOLE
        ix=np.flatnonzero(np.any(area[:,:3]>0,axis=1));it=np.flatnonzero(area[:,3]>0)
        if first_other is None and len(ix):
            k=ix[0];first_other=dict(t=float(clock[k]),feet=np.flatnonzero(area[k,:3]>0).tolist())
        if first_target is None and len(it):
            k=it[0];first_target=dict(t=float(clock[k]),area_fraction=float(area[k,3]),Fz_N=float(normal[k,3]))
        before=clock<first_other['t']-1e-8 if first_other else np.ones(len(clock),bool)
        after_authorized=clock>=cutoff-1e-8
        best_before=max(best_before,float(area[before,3].max(initial=0.)))
        best_after=max(best_after,float(area[after_authorized&before,3].max(initial=0.)))
        yes=(area[:,3]>=.2)&before
        for a,b in runs(yes):
            if a!=0 or span_start is None:span_start=float(clock[a])
            span=float(clock[b-1]-span_start)
            longest_span=max(longest_span,span)
            if span>=.04-1e-8 and first_sustained is None:first_sustained=span_start
            if b<len(clock):span_start=None
        if not yes[-1]:span_start=None
    return dict(job=folder.parent.name,branch=folder.name,case=row['case'],seed=row['initial_seed'],
        source_prefix_sha256=row['source_prefix_sha256'],physical_s=round(samples*DT,6),clearance_onset_s=early,
        earliest_confirmed_flight_s=cutoff,first_other_load=first_other,first_RR_any_contact=first_target,
        max_RR_before_other_fraction=best_before,max_RR_before_other_after_flight_confirmed_fraction=best_after,
        longest_RR_before_other_at_least20pct_span_s=longest_span,first_RR_40ms_onset_s=first_sustained,
        other_during_clearance_confirmation=bool(first_other and first_other['t']<cutoff),
        primary_outcome_unchanged=r['success'])

def main():
    req=OUT/'receipt.json';source=read(req)
    groups={};summary={}
    # Paired primary development trajectories plus distinct controller/gap development cells.
    # P2 snapshot and E observations remain in the first-release report, and are not borrowed as P1 tasks.
    for code in ('P1-dynamic','P1-forced-gap-v2'):
        recorded=source['observations'][code]
        out=[one(row) for row in recorded if row.get('first_later_continuous_geometric_clearance_s') is not None]
        groups[code]=out
        summary[code]=dict(registered=len(recorded),analyzed=len(out),source_prefixes=len({row['source_prefix_sha256'] for row in out}),
                any_RR_before_interference=sum(v['max_RR_before_other_fraction']>0 for v in out),
                any_RR_after_causal_confirmation_before_interference=sum(v['max_RR_before_other_after_flight_confirmed_fraction']>0 for v in out),
                sustained_before_interference=sum(v['first_RR_40ms_onset_s'] is not None for v in out),
                other_within_first_40ms=sum(v['other_during_clearance_confirmation'] for v in out),
                no_other_loaded_before_query_ended=sum(v['first_other_load'] is None for v in out),
                max_preinterference_overlap=max((v['max_RR_before_other_fraction'] for v in out),default=None),
                max_preinterference_loaded_span_s=max((v['longest_RR_before_other_at_least20pct_span_s'] for v in out),default=None))
    output=dict(analysis='observed RR loading opportunity following documented FR flight; frozen scores unchanged',
                source_diagnostic_sha256=hashlib.sha256(req.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='same recorded motions, no policy rerun; this event-clock analysis gives no alternative-policy effect',
                new_physics_steps=0,formal_used=0,formal_queries=0,summary=summary,groups=groups)
    tmp=OUT/'post-clearance.writing';tmp.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n');tmp.replace(OUT/'post-clearance.json')
    print(json.dumps(summary))
if __name__=='__main__':main()
