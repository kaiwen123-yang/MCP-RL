"""Reconstruct every executing candidate from original issued sequences and complete native WBC rows."""
import json
from pathlib import Path
import numpy as np

H=14
STEP=.025


def blocks(query):
    p=query/'c-candidates.json'
    if not p.is_file():return
    plans=[d for d in json.loads(p.read_text()) if d.get('candidates') and 'force_sequence' in d]
    if not plans:return
    starts=np.asarray([p['absolute_time_s'] for p in plans])
    forces=np.asarray([p['force_sequence'] for p in plans])
    for chunk in sorted((query/'w55-f').glob('control-*.npz')):
        with np.load(chunk) as wbc:
            times=wbc['time']
            which=np.searchsorted(starts,times+1.e-9,side='right')-1
            ages=times-starts[np.maximum(0,which)]
            valid=(which>=0)&(ages>=-1e-9)&(ages<H*STEP)
            if not valid.any():continue
            ix=np.clip(np.floor(ages[valid]/STEP+1e-8).astype(int),0,H-1)
            yield dict(time=times[valid],decision=which[valid]+1,
                force_intent=forces[which[valid],ix],force_MPC=wbc['mpc_force'][valid],
                force_redistributed=wbc['redistributed_force_target'][valid],force_WBC=wbc['force'][valid],
                command=wbc['mapped_u'][valid],torque_solved=wbc['tau_total'][valid],
                measured_force=wbc['w59_measured_grf'][valid])
