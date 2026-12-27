"""Independent NumPy verification of the frozen E4 ensemble at all saved W3 delivery anchors."""
from .common import *
from . import e4,e4_data as d,e5,j2,motion_export as out,motion_stats as stats
from collections import defaultdict
import numpy as np


def ensemble_report():
    _,models,freeze=e5.prior()
    rev=e5.CFG['E4']
    rows=[]
    for parent in e4.w3.TEST:
        key=e4.packet(parent)
        name=e5.UP/key/'samples.npz'
        info=j2.signed(e5.UP,rev,key)
        check(info['parent']==parent and info['digest']==sha(name),'verified packet')
        with np.load(name)as f:x,y,b,c=(f[k].astype(float)for k in ['x','y','b','context'])
        estimate=np.mean([d.predict(x,m)for m in models],0)
        F=x[:,4:8]+20.*y[:,:4]
        raw=x[:,4:8]
        accel=x[:,9:13]
        check(np.all(accel>=0.) and np.max(abs(x[:,13:17]-np.minimum(raw,accel)))<1.e-4,'analytic definition')
        corrected=np.maximum(0.,raw+np.clip(estimate[:,:4]*20.,-30.,30.))
        residual=estimate[:,4:6]*.012
        v_err=-y[:,4:6]*.012
        for q in info['traces']:
            a=slice(q['begin'],q['end'])
            rms=lambda y:float(np.mean(y**2)**.5)
            vec=lambda y:float(np.mean(np.sum(y**2,axis=1))**.5)
            near=(F[a].min(1)<.10*d.BW)&(F[a].max(1)>.65*d.BW/2)
            r=dict(parent=parent,slot=q['slot'],setting=q['setting'],controller=q['variant'],clock=q['clock'],
                   ticks=len(x[a]),trace=q['source_sha256'],speed=q['speed'],failed=q['failed'],
                   raw_force=rms(raw[a]-F[a]),corrected_force=rms(corrected[a]-F[a]),
                   acceleration_force=rms(accel[a]-F[a]),guard_force=rms(x[a,13:17]-F[a]),
                   end_velocity_raw=vec(v_err[a]),end_velocity_corrected=vec(v_err[a]+np.clip(residual[a],-.08,.08)),
                   above_force_cap=int(np.sum(np.abs(20.*estimate[a,:4])>30.)),
                   impact_anchors=int(near.sum()),above_velocity_cap=int(np.sum(np.abs(residual[a])>.08)))
            rows.append(r)
    check(len(rows)==768 and len({r['parent'] for r in rows})==32,'delivery extent')
    paired=[];means=[]
    for controller in ['no_veto','archive']:
        for clock in ['all','clean','fifo','bias','decimate']:
            samples=[r for r in rows if r['controller']==controller and (clock=='all'or r['clock']==clock)]
            single=dict(controller=controller,clock=clock,parents=len({r['parent']for r in samples}),
                       assignments=len(samples),ticks=sum(r['ticks'] for r in samples))
            for metric in ['raw_force','corrected_force','acceleration_force','guard_force','end_velocity_raw','end_velocity_corrected']:
                single[metric]=float(np.mean([q[metric] for q in samples]))
            means.append(single)
            for arm,ref in [('corrected_force','acceleration_force'),('corrected_force','raw_force'),
                            ('corrected_force','guard_force'),('end_velocity_corrected','end_velocity_raw')]:
                delta=defaultdict(list)
                for q in samples:delta[q['parent']].append(q[arm]-q[ref])
                paired.append(stats.paired_values(delta,len(samples),arm,arm,ref,controller+'/'+clock))
    out.write('e4/ensemble-rows.csv',rows);out.write('e4/ensemble-means.csv',means)
    out.write('e4/ensemble-difference.csv',paired)
    put(out.OUT/'e4/ensemble-source.json',freeze)
    print('matched paths',len(rows),'anchors',sum(q['ticks']for q in rows))
    for t in means:
        if t['clock']=='all':print(t)


if __name__=='__main__':ensemble_report()
