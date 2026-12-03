"""Match actual E/F-independent route decisions at native post-step force times, including all task failures."""
from pathlib import Path
import numpy as np
from w62.motion.world import read,save
from w63.cd_align import samples
from w63.reorient_task_geometry import STORE

ID='reorient-C-directed-matched-ports-v1'

def trace_window(folder,start,stop):
    rows=[]
    for file in sorted(folder.glob('actuation-*.npz')):
        with np.load(file) as z:a=z['signal']
        ticks=np.rint(a[:,0].astype(float)/.0002).astype(int)
        ids=(ticks>=round(start/.0002)) & (ticks<=round(stop/.0002))
        if ids.any():rows.append(a[ids,:37])
        if ticks[-1]>=round(stop/.0002):break
    return np.vstack(rows) if rows else np.empty((0,37))

def main():
    rows=[]
    for case in 'AB':
        d=STORE/('reorient-C-directed-shuttle-'+case);info=read(d/'receipt.json')
        a,b=info['branches']['nominal'],info['branches']['directed']
        row=dict(case=case,source=info['source_prefix'],both_route_completed=bool(a['success'] and b['success']),
            delta_actual_work_J=b['absolute_work_J']-a['absolute_work_J'] if a['success'] and b['success'] else None,
            relative_work_difference=None if not(a['success'] and b['success']) else (b['absolute_work_J']/a['absolute_work_J']-1),
            real_outcomes={'nominal':a['reason'],'directed':b['reason']},decision_epochs=[])
        rows.append(row)
        for phase,choice in (b.get('directed_route') or {}).get('phase_choices',{}).items():
            t=choice['at'];end=min(t+.35,a['query_end_s'],b['query_end_s'])
            if end<=t:continue
            native=[trace_window(d/branch,t,end) for branch in ('nominal','directed')]
            if len(native[0])!=len(native[1]) or not np.array_equal(native[0][:,0],native[1][:,0]):raise ValueError('Native clock mismatch')
            u0,u1=[samples(d/branch,t) for branch in ('nominal','directed')]
            diffs={}
            for h in u0:
                sa,sb=u0[h],u1[h]
                if sa.get('force_post_time_s') is None or sb.get('force_post_time_s')!=sa['force_post_time_s']:continue
                diffs[h]=dict(physical_force_time_s=sa['force_post_time_s'],grf_difference_L2_N=float(np.linalg.norm(sa['grf_N']-sb['grf_N'])),
                    held_command_difference_L2_rad=float(np.linalg.norm(sa['held_u_rad']-sb['held_u_rad'])),
                    foot_position_difference_L2_m=float(np.linalg.norm(sa['foot_xyz_m']-sb['foot_xyz_m'])))
            row['decision_epochs'].append(dict(phase=phase,time_s=t,nominal=0,directed=choice['chosen'],physical_window_end_s=end,
                actual_poststep_samples=len(native[0]),max_abs_actuator_force_difference_Nm=float(np.abs(native[0][:,13:25]-native[1][:,13:25]).max()),
                same_absolute_time=diffs))
    d=STORE/ID;d.mkdir(exist_ok=True,parents=True)
    save(d/'receipt.json',dict(id=ID,status='complete',rows=rows,physics_steps=0,formal_used=0,
        interpretation='Two development route checks; directed and nominal start from the same living fork. Work reported only for complete matched pairs, never an estimate of independent material-history benefit.'))
def segment_work():
    rows=[]
    for case in 'AB':
        d=STORE/('reorient-C-directed-shuttle-'+case)
        parent=read(d/'receipt.json');n,alt=parent['branches']['nominal'],parent['branches']['directed']
        dec=alt['directed_route']['phase_choices'].get('return')
        if dec is None:
            rows.append(dict(case=case,reason='no_return_decision'));continue
        start=n['query_start_s'];end=min(n['query_end_s'],alt['query_end_s']);t=dec['at']
        cut=[start,t,min(t+.35,end),min(t+2.,end),end];work={}
        for lab in ('nominal','directed'):
            z=trace_window(d/lab,start,end);clock=np.rint(z[:,0].astype(float)/.0002)*.0002
            energy=np.abs(z[:,1:13].astype(float)*z[:,13:25].astype(float)).sum(axis=1)*.0002
            work[lab]=[float(energy[(clock>lo+1.e-8)&(clock<=hi+1.e-8)].sum()) for lo,hi in zip(cut,cut[1:])]
        rows.append(dict(case=case,reason='observed',cuts_s=cut,work_J=work,delta_J=np.asarray(work['directed'])-work['nominal'],
            predicted_work_quick_J=next(m['terms']['work']*400. for m in dec['model'] if m['mode']==0),
            predicted_work_selected_J=next(m['terms']['work']*400. for m in dec['model'] if m['mode']==dec['chosen'])))
    save(STORE/ID/'energy-segments.json',dict(rows=rows,physics_steps=0,method='abs(total actuator force times joint velocity) integrated at original poststep 5 kHz time in four disjoint windows; only overlapped duration compared.'))
if __name__=='__main__':
    import sys
    segment_work() if sys.argv[1:]==['--energy-segments'] else main()
