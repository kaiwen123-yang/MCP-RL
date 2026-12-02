"""Settle a new option-clock cost on measured historical paths; no W63 on-policy samples."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from w63.ef_cost import write, JOBS

SOURCE = Path('/root/autodl-tmp/MCP-RL-w62/work/w62/w62-f16-world-response-v4/simultaneous')

def replay(path, device):
    result = json.loads((path/'result.json').read_text())
    with np.load(path/'trajectory.npz') as archive:
        control = archive['control']
    start, end = (result[key] for key in ('query_start_s','query_end_s'))
    decisions = json.loads((path/'observed-history-decisions.json').read_text())
    times = np.array([start]+[row['time_s'] for row in decisions if start+1e-7 < row['time_s'] < end-1e-7]+[end])
    acc = torch.zeros((len(times)-1,4), device=device, dtype=torch.float64)
    edges = torch.tensor(times[1:-1], device=device, dtype=torch.float64)
    steps = 0
    for action_file,material_file in zip(sorted(path.glob('actuation-*.npz')), sorted(path.glob('material-*.npz')), strict=True):
        with np.load(action_file) as archive:
            actuator = torch.as_tensor(archive['signal'], device=device,dtype=torch.float64)
        with np.load(material_file) as archive:
            mat = torch.as_tensor(archive['foot'], device=device,dtype=torch.float64)
        if len(actuator)!=len(mat): raise ValueError(f'Unpaired force/actuator clocks {path}')
        dt = mat[:,1]-mat[:,0]
        if torch.max((actuator[:,0]-mat[:,1]).abs())>2e-6: raise ValueError('Actuator hold clock mismatch')
        bins = torch.bucketize(mat[:,0].contiguous()+1e-8,edges)
        mech = (actuator[:,1:13]*actuator[:,13:25]).abs().sum(1)
        loaded = ((mat[:,2:6]>0.5)&(actuator[:,27:37:3]>1.0))
        sink = ((-mat[:,8:18:3]).clamp_min(0)*loaded).sum(1)/loaded.sum(1).clamp_min(1)
        slip = (actuator[:,37:].reshape(-1,4,3)[:,:,:2].norm(dim=-1)*(actuator[:,27:37:3]>1)).sum(1)
        acc.index_add_(0,bins,dt[:,None]*torch.stack((torch.ones_like(dt),mech,slip,sink),dim=1))
        steps += len(mat)
    physical = acc.cpu().numpy()
    # Timing intervals and work are exactly additive on the real option clock, including predecision prefix.
    # Sinkage and slip here are measured diagnostics under explicit load thresholds, not W63 policy observations.
    return dict(path=str(path),material=result['specimen'],case=result['case'],code=result['code'],
                full_5khz_rows=steps,query_steps=result['query_steps'],intervals=len(physical),
                time_s=float(physical[:,0].sum()),absolute_work_J=float(physical[:,1].sum()),
                work_receipt_difference_J=float(physical[:,1].sum()-result['absolute_work_J']),
                loaded_slip_m=float(physical[:,2].sum()),sinkage_m_s=float(physical[:,3].sum()),
                source_sha256=hashlib.sha256((path/'result.json').read_bytes()).hexdigest(),
                option_boundaries_s=times.tolist(),interval_values=physical.tolist(),
                route_returned=result['route_returned'],old_mechanism_matched=bool(result['history']['matches']),
                mechanism_independent_route_success=bool(result['completed_query_window'] and result['route_returned']))

def run(job):
    folder=JOBS/job
    folder.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda')
    paths=[SOURCE/str(seed)/f'final-{i:02d}'/'frozen' for seed in (6281,6282,6283) for i in range(8)]
    rows = []
    for path in paths:
        native=path/'trajectory.npz'
        if not native.is_file() or not list(path.glob('actuation-*.npz')) or not list(path.glob('material-*.npz')):
            rows.append(dict(path=str(path),state='original_missing'))
        else:
            rows.append(replay(path,device))
        write(folder/'live.json',dict(examined=len(rows),planned=len(paths),W63_physics_steps=0))
    available=[row for row in rows if 'intervals' in row]
    write(folder/'option-clock-replay.json',rows)
    return dict(status='completed',backend=torch.cuda.get_device_name(),development='new semi-Markov partition of existing native physical traces',
                planned_source_paths=len(paths),available=len(available),source_missing=len(paths)-len(available),
                archived_physics_rows_replayed=sum(r['full_5khz_rows'] for r in available),
                matched_only_old=sum(r['old_mechanism_matched'] for r in available),
                route_complete_without_match=sum(r['mechanism_independent_route_success'] and not r['old_mechanism_matched'] for r in available),
                option_intervals=sum(r['intervals'] for r in available),
                max_absolute_work_disagreement_J=max((abs(r['work_receipt_difference_J']) for r in available),default=None),
                measured_sums=['duration_s','absolute_work_J','loaded_slip_m','sinkage_integral_m_s'],
                W63_robot_physics_steps=0,training_events_used=0,policy_updates=0)
