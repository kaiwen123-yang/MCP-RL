"""Read exact post-integration 5 kHz force and native pose clocks for already recorded C forks."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

STAMPS=(.020,.100,.350)
METHODS=('fixed_cpu','mppi_cpu','mppi_gpu')
JOBS=Path('work/w63/jobs')


def jobs(root):
    return [dict(id=f'c-clock-{i:02d}',argv=[sys.executable,'-m','w63.cd_align',str(i)],slots=1,
                 deps=[],after_terminal=[f'c-three-actions-{i:02d}'],scratch_gib=.02,lane='C') for i in range(32)]


def read(path):
    return json.loads(Path(path).read_text())


def samples(folder,start):
    stamps=np.asarray(STAMPS)+start
    result={str(h):dict(requested_absolute_s=float(t)) for h,t in zip(STAMPS,stamps)}
    with np.load(folder/'trajectory.npz') as data:
        z=data['control']
    if len(z):
        for h,t in zip(STAMPS,stamps):
            k=int(np.argmin(abs(z[:,0].astype(float)-t)))
            record=result[str(h)]
            if abs(float(z[k,0])-t)<2.e-6:
                record.update(pose_time_s=float(z[k,0]),foot_xyz_m=z[k,62:74].reshape(4,3),body_xyz_m=z[k,1:4])
            # At every requested instant compare the command that was actually held
            # until that boundary, not the new command issued for its next interval.
            k=int(np.argmin(abs(z[:,0].astype(float)-(t-.002))))
            if abs(float(z[k,0])-(t-.002))<2.e-6:
                record.update(held_command_start_s=float(z[k,0]),held_u_rad=z[k,38:50])
    # Records are float32 on disk. Match within 2 us at these absolute times;
    # the nearest different force sample is 200 us away.
    for file in sorted(folder.glob('actuation-*.npz')):
        with np.load(file) as data:
            a=data['signal']
            if not len(a):continue
            for h,t in zip(STAMPS,stamps):
                k=int(np.argmin(np.abs(a[:,0].astype(float)-t)))
                if abs(float(a[k,0])-t)<2.e-6:
                    result[str(h)].update(force_post_time_s=float(a[k,0]),grf_N=a[k,25:37].reshape(4,3),force_chunk=file.name)
    final=folder/'w63-response-end.npz'
    if final.is_file():
        with np.load(final) as d:
            for r in result.values():
                if abs(float(d['time'])-r['requested_absolute_s'])<2.e-6:
                    r.update(pose_time_s=float(d['time']),foot_xyz_m=d['feet'],body_xyz_m=d['body'])
    return result


def selected(folder):
    decision=read(folder/'candidate-model/event-001/decision.json')
    for p in sorted((folder/'candidate-model/event-001').glob('*/model-prediction.json')):
        r=read(p)
        if (r['option']==decision['selected'] and r['physical_cost_prediction']==decision['physical_cost_prediction']
                and r['samples']==decision['samples']):
            return p.parent
    raise ValueError('Saved winning model branch is absent')


def execute(i):
    ident=f'c-clock-{i:02d}'
    source=f'c-three-actions-{i:02d}'
    folder=JOBS/source
    out=JOBS/ident
    records=[]
    for method in METHODS:
        path=folder/method
        q=path/'result.json'
        if not q.is_file():
            records.append(dict(method=method,status='unrun_or_interrupted'))
            continue
        r=read(q)
        meta=dict(method=method,source_missing=r['source_missing'],real_query_steps=r['query_steps'],
                  source_sha256=r['source_prefix_sha256'],physical_termination=r.get('physical_termination'))
        if not (path/'candidate-model/event-001/decision.json').is_file():
            records.append(dict(meta,status='no_prediction_issued'))
            continue
        model=selected(path)
        p=samples(model,r['query_start_s']);a=samples(path,r['query_start_s'])
        paired={}
        for stamp in map(str,STAMPS):
            m,b=p[stamp],a[stamp]
            entry=dict(requested_absolute_s=b['requested_absolute_s'])
            for key,field,time in [('grf_N','force_L2_N','force_post_time_s'),('foot_xyz_m','foot_position_L2_m','pose_time_s'),
                                   ('body_xyz_m','body_position_L2_m','pose_time_s'),('held_u_rad','held_command_L2_rad','held_command_start_s')]:
                if key in m and key in b:
                    entry[field]=float(np.linalg.norm(m[key]-b[key]))
                    entry[time]=[m[time],b[time]]
                else:entry[field]=None
            paired[stamp]=entry
        records.append(dict(meta,status='paired',model_folder=str(model),real_folder=str(path),
                            same_clock_errors=paired,interpretation='Unavailable terminal poses remain null on older half-open 500 Hz streams.'))
    data=dict(id=ident,status='completed',source_job=source,physics_steps=0,predictor_steps=0,branches=records,
              source_receipt_sha256=hashlib.sha256((folder/'receipt.json').read_bytes()).hexdigest()
              if (folder/'receipt.json').is_file() else None)
    out.mkdir(exist_ok=True,parents=True)
    (out/'receipt.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':execute(int(sys.argv[1]))
