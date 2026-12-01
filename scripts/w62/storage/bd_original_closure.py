"""Compare completed original B×D route stages before releasing their numbered process chunks."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import numpy as np

BASE=Path('/root/autodl-tmp/MCP-RL-w62-control')
DATA=BASE/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control'
QUEUE=BASE/'work/w62/runtime-67bc295f1b05/work/w62-results/bd-original-queue/queue.json'
JOBS=BASE.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'
EXACT=re.compile(r'w62-bd-(library|b1_material)-(base|geometry_phase)-67bc295f1b-([ab])-(e30|e60|e300|e600)')
CHUNK=re.compile(r'(?:physical|material|w55-f/control)-[0-9]+\.npz')


def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def measure():
    queue=read(QUEUE)
    if queue['remaining'] or queue['workers']:return
    records={}
    for file in (DATA/'attempts').glob('w62-bd-*.json'):
        m=EXACT.fullmatch(file.stem)
        if not m:continue
        gait,control,case,stage=m.groups()
        d=read(file);raw=Path(d['raw'])
        receipt=DATA/d['receipt']
        if d['stage_status']!='passed' or read(JOBS/(file.stem+'.json'))['state']!='ended' or read(receipt)['status']!='verified':continue
        original=raw.parent.parent/'episodes'/(file.stem+'.json');r=read(original)
        trajectory=raw/'trajectory.npz'
        with np.load(trajectory) as z:
            t=z['time'];dt=np.diff(t)
            q=z['qpos'];v=z['qvel'];ref=z['command_velocity']
            moving=np.linalg.norm(ref[:-1,:2],axis=1)>.01
            xy=np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)
            track=np.sum((v[:-1,:2]-ref[:-1,:2])**2,axis=1)
            secs=float(dt[moving].sum())
            stats=dict(path_length_m=float(xy.sum()),commanded_motion_s=secs,
               moving_path_m=float(xy[moving].sum()),moving_vxy_vector_RMSE_m_s=float(np.sqrt((dt[moving]@track[moving])/secs)))
        allocated=sum(p.stat().st_blocks*512 for p in raw.rglob('*.npz') if CHUNK.fullmatch(p.relative_to(raw).as_posix()))
        records.setdefault((case,stage),{})[gait+'/'+control]=dict(attempt=file.stem,status=d['stage_status'],raw=str(raw),
            result_sha256=d['result_sha256'],trajectory_sha256=sha(trajectory),simulation_s=r['simulation_s'],physical_samples=r['physical_samples'],
            completed_round_trips=r['completed_round_trips'],legal_trips=r['legal_route']['completed_roundtrips'],video=d['video']['frames'],
            clock_endpoint_pts_s=d['video']['last_pts_s'],release_receipt=str(receipt),release_receipt_sha256=sha(receipt),
            initial_eligible_native_chunks_allocated_B=allocated,**stats)
    (DATA/'comparisons').mkdir(exist_ok=True)
    for (case,stage),rows in records.items():
        if len(rows)!=4:continue
        key=DATA/'comparisons'/f'BD-original-{case}-{stage}.json'
        if key.exists():continue
        obj=dict(asof=datetime.now().astimezone().isoformat(),case=case,stage=stage,frozen_runtime='67bc295f1b058816f577a52cd28390b7b2ff2780',
            queue=str(QUEUE),by_method=rows,scope='Complete common-clock original B0/B1 and D0/D1 routes. Motion statistics use the 500 Hz measured trajectory and times with commanded horizontal speed >0.01 m/s.',
            permitted_release='Only previously published numbered material/physical/control chunks via validated H readback. Models, trajectories, policy streams and compact stage prerequisites remain at their original paths.')
        tmp=key.with_suffix('.writing');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(key)
    print('comparable cases',len(records),'native original runs',sum(map(len,records.values())),flush=True)


if __name__=='__main__':measure()
