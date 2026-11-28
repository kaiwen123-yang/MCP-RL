"""Replay recorded 5 kHz sole boundaries from full E30 snapshots against the next recorded column state."""
from pathlib import Path
from time import perf_counter
import json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from tm02.s1_contact import Ground
from tm02.s1_material import ReferenceColumns
from s1_w60_cpu_observer import grow_cells
import physics
RAW=ROOT/'work/w61/learning/cpu-exact-v1/native-originals/w61-e-cpu-exact-v1-native-a-e30'
WORK=ROOT/'work/w61/learning/execution-speed-v2'
PARAMS=json.loads((ROOT/'experiments/tm02/r2-multihistory.json').read_text())['reference_material']['parameters']
FIELDS=('e','q','stress','loaded','last_owner','last_area','last_normal')

def make(rows,fast):
    g=Ground({'id':'tm02_anchor'},PARAMS)
    keys=[(int(x),int(y)) for x,y in rows[:,1:3]]
    grow_cells(g,keys)
    for field,arr in zip(FIELDS,(rows[:,3:5],rows[:,5:7],rows[:,7:9],rows[:,9].astype(bool),rows[:,10].astype(int),rows[:,11],rows[:,12])):
        setattr(g,field,arr.copy())
    if fast:
        from types import MethodType
        g.footprint=MethodType(physics.footprint,g)
        g.law.step=MethodType(physics.reference_step,g.law)
    return g

def same(a,b):
    return a.shape==b.shape and a.tobytes()==b.tobytes()

def run(case='A'):
    source=RAW if case=='A' else ROOT/'work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01/final-originals/w61-e-final-ppo-s6001-v000-b-e30-nominal'
    rows=[];packets=[]
    for chunk in (5,7,9,11,14,17,22,25,28):
        with np.load(source/f'material-{chunk:04d}.npz') as f:
            cells=f['cells'];foot=f['foot']
        if not len(cells):continue
        times,offset=np.unique(cells[:,0],return_index=True);offset=np.r_[offset,len(cells)]
        for i in (10,95,225,357):
            if i+1>=len(times):continue
            start=times[i];end=times[i+1]
            cols=cells[offset[i]:offset[i+1]]
            truth=cells[offset[i+1]:offset[i+2]]
            moves=foot[(foot[:,0]>=start-1.e-10)&(foot[:,1]<=end+1.e-10)]
            if len(moves)!=10:raise ValueError((chunk,i,len(moves)))
            outputs={};candidates=[];durations={}
            for fast in (False,True):
                g=make(cols,fast)
                if not fast:
                    captured=make(cols,False)
                    base=captured.law.step
                    def capture(e,q,n,dt,mask):
                        if len(candidates)<3:
                            candidates.append((e.copy(),q.copy(),n.copy(),dt,mask.copy()))
                        return base(e,q,n,dt,mask)
                    captured.law.step=capture
                    row=moves[0]
                    captured.step(row[6:18].reshape(4,3),row[18:30].reshape(4,3),.0002,row[1],log=True)
                forces=[]
                t=perf_counter()
                for row in moves:
                    v=g.step(row[6:18].reshape(4,3),row[18:30].reshape(4,3),.0002,row[1],log=True)
                    forces.append(v[0])
                durations[fast]=perf_counter()-t
                outputs[fast]=[getattr(g,k).copy() for k in FIELDS]+[np.array(forces)]
            expected=(truth[:,3:5],truth[:,5:7],truth[:,7:9],truth[:,9].astype(bool),truth[:,10].astype(int),truth[:,11],truth[:,12])
            baseline=all(same(x,y) for x,y in zip(outputs[False],expected)) and same(outputs[False][-1],moves[:,30:42].reshape(-1,4,3))
            equal=all(same(x,y) for x,y in zip(outputs[False],outputs[True]))
            rows.append(dict(chunk=chunk,start_s=start,cells=len(cols),original_matches_saved=baseline,
                 candidate_bitwise=equal,old_wall_s=durations[False],new_wall_s=durations[True],physical_steps=len(moves)))
            packets.extend(candidates)
    replay={}
    for i,(e,q,n,dt,mask) in enumerate(packets):
        for k,v in zip(('e','q','normal','dt','fixed'),(e,q,n,dt,mask)):replay[f'{i}_{k}']=v
    np.savez_compressed(WORK/f'world-column-{case}.npz',**replay)
    report=dict(case=case,source=str(source),windows=rows,physical_steps=sum(x['physical_steps'] for x in rows),saved_column_calls=len(packets),
        bitwise=all(x['candidate_bitwise'] for x in rows),recorded=all(x['original_matches_saved'] for x in rows),
        wall_speedup=sum(x['old_wall_s'] for x in rows)/sum(x['new_wall_s'] for x in rows))
    (WORK/f'world-replay-{case}.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='windows'},flush=True)
    if not report['bitwise'] or not report['recorded']:print([x for x in rows if not x['candidate_bitwise'] or not x['original_matches_saved']][:3])

if __name__=='__main__':
    for case in ('A','B'):run(case)
