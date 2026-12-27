"""Compare actual foot loading, joint activity and trunk motion. Post hoc descriptive evidence."""
from . import motion_export as out,w2,d4
from .common import *
from collections import defaultdict
import csv,numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path

OLD=ROOT/'results/terrain_memory/p14/contact-20261226'
FEATURES=['speed','knee_hz','load_hz','duty','duty_lo','duty_hi','planned_duty','mismatch','rp_rate_rms',
          'tilt_sd_deg','joint_speed_rms','knee_span','turn','lateral','roll_sd_deg','pitch_sd_deg','z_std_mm']


def rows(name):
    with (OLD/(name+'.csv')).open() as f:return list(csv.DictReader(f))


def population():
    sources=[('Go2','g2-windows'),('W2','w2-windows')]
    groups=defaultdict(list);members=[]
    for source,name in sources:
        for r in rows(name):
            if source=='Go2' and (r['terrain']!='flat' or r['gait']!='trot'):continue
            if source=='W2' and (r['profile']!='plain' or float(r['start'])<4.0):continue
            if r['forward_straight']!='True' or abs(float(r['delta_speed']))>=.10:continue
            for v in (.3,.5,.7,.9):
                if v-.05<=float(r['speed'])<v+.05:
                    arm=r.get('variant','external')
                    unit=r.get('parent',r.get('trial'))
                    fields={key:float(r[key]) if r[key] else None for key in FEATURES}
                    members.append(dict(source=source,arm=arm,band=v,unit=unit,start=r['start'],**fields))
                    groups[source,arm,v,unit].append(fields)
    out.write('gait/windows.csv',members)
    by_unit=defaultdict(list)
    for (source,arm,v,i),obs in groups.items():
        summary=dict(source=source,arm=arm,band=v,unit=i,n=len(obs))
        for key in FEATURES:
            values=[x[key]for x in obs if x[key]is not None]
            summary[key]=float(np.median(values))if values else None
        by_unit[source,arm,v].append(summary)
    out.write('gait/units.csv',[r for t in by_unit.values()for r in t])
    report=[]
    for (source,arm,v),t in sorted(by_unit.items()):
        a=dict(source=source,arm=arm,band=v,units=len(t),windows=sum(q['n']for q in t))
        for key in FEATURES:
            values=[q[key]for q in t if q[key]is not None]
            if values:a[key],a[key+'_low'],a[key+'_high']=np.quantile(values,[.5,0,1]).tolist()
        report.append(a)
    out.write('gait/bands.csv',report)
    return report


def frequency(x):
    u=x-x.mean(0)
    win=np.hanning(len(x))[:,None]
    power=np.sum(np.abs(np.fft.rfft(u*win,n=4096,axis=0))**2,axis=1)
    hz=np.fft.rfftfreq(4096,.01)
    return float(hz[np.argmax(power*((hz>.7)&(hz<7.)))])


def geometry(model,d,state,forces):
    import mujoco as mj
    xyz=[];rows=[]
    for q,f in zip(state,forces):
        diag=np.flatnonzero(f>=15.)
        if len(diag)!=2 or diag.sum()!=3:continue
        d.qpos[:]=q[:19];d.qvel[:]=q[19:]
        mj.mj_fwdPosition(model,d)
        g=d.geom_xpos[np.array([26,39,52,65])[diag]].copy()
        g[:,2]-=.022
        c=d.subtree_com[1]
        line=g[1,:2]-g[0,:2]
        unit=line/np.linalg.norm(line)
        delta=c[:2]-g[0,:2]
        distance=unit[0]*delta[1]-unit[1]*delta[0]
        z=c[2]-g[:,2].mean()
        rows.append([distance,z,9.81*distance/z])
    if not rows:return dict(two_support=0)
    a=np.array(rows)
    return dict(two_support=len(a),fraction=len(a)/len(state),line_rms_mm=float(1000*np.mean(a[:,0]**2)**.5),
                line_p95_mm=float(1000*np.quantile(abs(a[:,0]),.95)),
                lateral_accel_rms=float(np.mean(a[:,2]**2)**.5))


def signed_w2():
    m,_=w2.sim.environment(w2.LIB)
    from mujoco import MjData
    d=MjData(m)
    rows=[];detail=[]
    for i in w2.IDS:
        job=w2.job(i,1);record=d4.signed('W2',job)
        if record['assigned']['route']!=0:continue
        for v in record['rows']:
            if v['profile']!='plain':continue
            f=d4.path('W2')/job/(v['key']+'.npz')
            check(sha(f)==v['trajectory_sha256']and v['completed'],'full state')
            with np.load(f)as a:
                state=a['state'][400:];load=a['loads'][2000::5];ev=a['events'][2000::5]
                check(state.shape==(400,37)and load.shape==(400,4),'window')
            y=Rotation.from_quat(state[:,[4,5,6,3]]).as_euler('xyz',degrees=True)
            ids=dict(parent=i,arm=v['variant'],speed=v['speed'])
            rows.append(dict(**ids,z_sd_mm=float(state[:,2].std()*1000),
                roll_sd_deg=float(y[:,0].std()),pitch_sd_deg=float(y[:,1].std()),
                roll_peak=frequency(y[:,0:1]),pitch_peak=frequency(y[:,1:2]),
                knee_peak=frequency(state[:,9:19:3]),foot_peak=frequency((load>15).astype(float)),
                high_load=float(load.max()),**geometry(m,d,state,load)))
            for j in range(0,len(y)):
                detail.append(dict(**ids,tick=2000+5*j,roll=round(y[j,0],5),pitch=round(y[j,1],5),
                   qfr=round(state[j,12],6),height=round(state[j,2],6),
                   fr_load=round(float(load[j,1]),3),fr_planned=int(ev[j,4]==0)))
    out.write('gait/straight.csv',rows);out.write('gait/straight-series.csv',detail)
    return rows


def secondary():
    table=rows('w2-rows');result=[]
    for v in (.3,.5,.7,.9):
        for arm in ('base','both','period'):
            t=[r for r in table if r['variant']==arm and float(r['speed'])==v]
            a=[r for r in t if r['qualified']=='True']
            n=sum(int(r['post_windows']or 0)for r in a)
            vals=[float(r['slip_m_m']) for r in a]
            result.append(dict(speed=v,variant=arm,assigned=len(t),strict=len(a),parents=len({r['parent']for r in t}),
                   count20=n,dropped20=sum(int(r['after_lift_loss']or 0)for r in a),
                   paths_with_drop=sum(int(r['after_lift_loss']or 0)>0 for r in a),
                   **{'slip_at_most_'+str(k):int((np.array(vals)<=k).sum())for k in (.01,.03,.05,.10)}))
    out.write('gait/tradeoffs.csv',result)


if __name__=='__main__':
    print('bands',len(population()))
    secondary()
    rows=signed_w2()
    for v in [.3,.5,.7,.9]:
        for a in ('both','period'):
            r=[x for x in rows if x['speed']==v and x['arm']==a]
            print(v,a,len(r),[round(float(np.median([t[k]for t in r])),3)for k in
                ('roll_sd_deg','pitch_sd_deg','roll_peak','pitch_peak','knee_peak','foot_peak','line_rms_mm','lateral_accel_rms')])
