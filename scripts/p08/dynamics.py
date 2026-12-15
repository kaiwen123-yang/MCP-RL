"""P08 post hoc mechanics. Closed rigid traces only, no integration, no training."""
from pathlib import Path
import csv, json, os, sys, hashlib, time, traceback, statistics
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import mujoco as mj

ROOT=Path(__file__).resolve().parents[2]
REV='569d3f8ca149d1efc8bfcde997c48bd9b6455fb7'
BASE=Path('/root/autodl-tmp')
P=BASE/('MCP-RL-p04-'+REV[:12])/'work/p04'
XML=BASE/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'
MASS=15.206408

def check(v,msg):
    if not v: raise ValueError(msg)
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def kin(q,v,m,d):
    # No integration. Whole-body COM, velocity and angular momentum in world frame.
    out=np.empty((len(q),9))
    qp,qv=d.qpos,d.qvel
    C,V,L=d.subtree_com[1],d.subtree_linvel[1],d.subtree_angmom[1]
    for j in range(len(q)):
        qp[:]=q[j];qv[:]=v[j]
        mj.mj_normalizeQuat(m,qp)
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        mj.mj_subtreeVel(m,d)
        out[j,:3]=C;out[j,3:6]=V;out[j,6:]=L
    return out

def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype('i1'))).reshape(-1,2)
def first(mask,n=1):
    for a,b in runs(mask):
        if b-a>=n:return int(a+n-1)
    return None
def span(mask):
    r=runs(mask)
    return int(2*(r[:,1]-r[:,0]).max(initial=0))
def ms(k):
    return None if k is None else int(2*k)
def rolling(x,n):
    y=np.r_[0.,x.cumsum()]
    return y[n:]-y[:-n]

def locomotion(q,v,f,k,lag):
    # Index 0 = release state. First force endpoint after release is index 1.
    w,x,y,z=q[:,3:7].T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    c,s=np.cos(yaw),np.sin(yaw)
    tilt=np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
    roll=np.degrees(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    rear=f[:,2:,2].sum(1)
    front=f[:,:2,2].sum(1)
    offset=f[:,:2,3:6].sum(1)-k[:,:3]*front[:,None]
    # Trailing 200ms COP. Exclude intervals with mean front load below 10 N.
    force=rolling(front[1:],100)
    num=rolling((c*offset[:,0]+s*offset[:,1])[1:],100)
    arm=np.divide(1000*num,force,out=np.full(len(num),np.nan),where=force>=1000)
    stop=first(rear[1:]<1,100)
    loss=None if stop is None else 1+stop
    back=None if loss is None else first(rear[loss+1:]>=14.917486248,21)
    hit=None if back is None else loss+1+back
    def arm_at(n):
        return float(arm[n-100]) if n<=len(q)-1 and np.isfinite(arm[n-100]) else None
    low=first(arm<100,21)
    # Rotate world-frame angular momentum into current body heading.
    hx=c*k[:,6]+s*k[:,7]
    hy=-s*k[:,6]+c*k[:,7]
    moments=f[:,:,6:9].sum(1)-np.cross(k[:,:3],f[:,:,:3].sum(1))
    roll_imp=(c*moments[:,0]+s*moments[:,1])[1:]*.002
    late=max(1,len(q)-250)
    ret=dict(arm_1s_mm=arm_at(500),arm_2s_mm=arm_at(1000),arm_3s_mm=arm_at(1500),
        arm_below100_confirm_ms=ms(None if low is None else low+100),
        rear_unload_ms=ms(loss),rear_reload_ms=ms(hit),
        rear_reload_lag_ms=ms(None if hit is None else hit-loss),rear_unloaded_longest_ms=span(rear[1:]<1),
        tilt15_ms=ms(first(tilt>15,21)),tilt_max_deg=float(tilt.max()),tilt_end_deg=float(tilt[-1]),
        roll_end_deg=float(roll[-1]),roll_L_abs_peak=float(abs(hx).max()),pitch_L_abs_peak=float(abs(hy).max()),
        roll_impulse_last500_Nms=float(roll_imp[late-1:].sum()),
        rear_mean_last500_N=float(rear[late:].mean()))
    # Require the entire comparison window to follow the fork.
    return ret,arm[lag:]

def brake(q,v,f,k,yaw):
    # Index zero = stop, 100..200 inclusive = the original 101-sample window.
    audit=slice(100,201)
    trunk=np.linalg.norm(v[:,:2],axis=1)
    com=np.linalg.norm(k[:,3:5],axis=1)
    j=int(100+trunk[audit].argmax())
    side=np.array([-np.sin(yaw),np.cos(yaw)])
    p=MASS*(k[:,3:5]@side)
    force=(f[:,:,0:2].sum(1)@side)
    reverse=first(p[1:]*p[0]<0)
    low=first(trunk[1:]<=.05)
    rebound=None if low is None else first(trunk[low+2:]>.05)
    mx=float(com[audit].max())
    root=float(trunk[j])
    return dict(trunk_peak=root,com_peak=mx,trunk_over=root>.05,com_over=mx>.05,
        trunk_only=root>.05 and mx<=.05,com_only=mx>.05 and root<=.05,
        trunk_peak_ms=ms(j),first_low_ms=ms(None if low is None else low+1),
        rebound_ms=ms(None if rebound is None else low+2+rebound),
        rebound_over_200=bool(trunk[100]<=.05 and np.any(trunk[101:]>.05)),
        vy_sign_change_ms=ms(None if reverse is None else reverse+1),
        lateral_p0=float(p[0]),lateral_p100=float(p[50]),lateral_p200=float(p[100]),
        lateral_p_peak=float(p[j]),opposite_at_peak=bool(p[j]*p[0]<0),opposite_since_100=bool(p[j]*p[50]<0),
        lateral_impulse_0_100=float(p[50]-p[0]),lateral_impulse_100_200=float(p[100]-p[50]),
        foot_impulse_100_200=float(.002*force[51:101].sum()),
        peak_trunk_minus_com=float(root-com[j]),peak_L=float(np.linalg.norm(k[audit,6:],axis=1).max())),None

def analyze(i):
    name=f'P04-dev-P8-r-{i:02d}'
    folder=P/name
    state=read(P/'P08-rigid/status.json')
    task=state['tasks'][name]
    check(task['stage']=='done' and state['source']==REV and sha(folder/'result.json')==task['result'],'source not terminal')
    r=read(folder/'result.json')
    check(r['id']==name and r['source']==REV and r['status']=='complete' and not r['blocked'] and
          r['plan']['block']==i and r['physical']==320 and r['replicas']==64,'source identity')
    for file in ('cases.json','traces.npz'):
        check(sha(folder/file)==r['files'][file],file)
    doc=read(folder/'cases.json')
    plan=r['plan']
    check(doc['plan']==plan and len(doc['rows'])==384,'case table')
    A=plan['family']=='A'
    check(sha(XML)=='31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a','model')
    m=mj.MjModel.from_xml_path(str(XML))
    check(abs(m.body_subtreemass[1]-MASS)<1e-6 and m.body('trunk').id==1,'mass')
    d=mj.MjData(m)
    with np.load(folder/'traces.npz',allow_pickle=False) as z:
        x={key:z[key] for key in ('qpos','qvel','wrench','first','reason','stop','restart','omega','fork','world')}
    rows=[];arms=[]
    for j,b in enumerate(doc['rows']):
        p=j%64
        a=int(x['stop'][j]);g=int(x['restart'][j]);cut=int(x['fork'][j]);e=int(x['first'][j])
        check(int(x['world'][j])==b['world']==doc['rows'][p]['world'] and b['fork_tick']==cut and
              plan['arms'][j//64]==b['arm'] and b['entered']==(e>=cut) and b['reason']==int(x['reason'][j]),'case mismatch')
        row={key:b.get(key) for key in ('world','arm','entered','changed_ticks','strict','fall12','full12','full16',
            'fall_extension','first_termination_s','reason','post_1s_swaps','window_front_arm_mm','window_com_peak_mps')}
        row.update(replica_comparable=doc['comparable'][p],seed=plan['seed'],panel=plan['panel'],block=i,
                   family=plan['family'],offset_ms=plan['offset_ms'],observed_ms=min(e+1,800)*20)
        rows.append(row)
        if not b['entered']:
            arms.append(None)
            continue
        start=(g if A else a)*10-1
        end=min((e+1)*10,8000 if A else g*10)
        if not A and end<g*10:
            arms.append(None)
            continue
        def unpack(key):
            out=x[key][start:end,j].astype(float)
            n=cut*10-start
            if j!=p and n>0:
                out[:n]=x[key][start:start+n,p]
            return out
        q,v,f=map(unpack,('qpos','qvel','wrench'))
        k=kin(q,v,m,d)
        if A:
            more,arm=locomotion(q,v,f,k,(cut-g)*10)
            audit=slice(801,1001)
        else:
            more,arm=brake(q,v,f,k,.02*x['omega'][:a,j].sum())
            audit=slice(100,201)
            check(abs(more['trunk_peak']-b['peak_mps'])<1e-6,'trunk replay')
        if b['window_com_peak_mps'] is not None:
            check(abs(np.linalg.norm(k[audit,3:5],axis=1).max()-b['window_com_peak_mps'])<1e-5,'COM replay')
        row.update(more)
        arms.append(arm)
    return rows,arms,r,task['result']

def pair(rows,arms,r):
    plan=r['plan'];A=plan['family']=='A'
    keys=('window_front_arm_mm','arm_1s_mm','arm_2s_mm','arm_3s_mm','rear_unload_ms','rear_reload_ms',
          'tilt15_ms','roll_L_abs_peak','pitch_L_abs_peak','rear_mean_last500_N','tilt_end_deg') if A else (
          'trunk_peak','com_peak','trunk_peak_ms','lateral_p_peak','peak_trunk_minus_com','peak_L',
          'lateral_impulse_0_100','lateral_impulse_100_200','foot_impulse_100_200')
    for j,row in enumerate(rows):
        base=rows[j%64]
        row.update(saved=int(row['strict'])>int(base['strict']),harmed=int(row['strict'])<int(base['strict']),
             survival_gain_ms=row['observed_ms']-base['observed_ms'],
             both_fell=bool(row['reason']&1 and base['reason']&1))
        for key in keys:
            if row.get(key) is not None and base.get(key) is not None:
                row['delta_'+key]=row[key]-base[key]
        if arms[j] is None or arms[j%64] is None:continue
        n=min(len(arms[j]),len(arms[j%64]))
        change=arms[j][:n]-arms[j%64][:n]
        good=change>=5.
        row.update(shared_arm_valid_ms=int(2*np.isfinite(change).sum()),
                   arm_gain5_ms=int(2*good.sum()),arm_gain5_longest_ms=span(good),
                   arm_gain5_last_ms=plan['offset_ms']+200+2*int(np.flatnonzero(good)[-1]) if good.any() else None)
    breakdown={}
    for name in plan['arms']:
        batch=[x for x in rows if x['arm']==name]
        check(len(batch)==64 and sum(x['saved'] for x in batch)==r['counts'][name]['saved'] and
              sum(x['harmed'] for x in batch)==r['counts'][name]['harmed'],'baseline accounting')
        count={k:sum(x[k] for x in batch) for k in ('entered','strict','fall12','full16','saved','harmed','both_fell')}
        def med(y):
            return dict(n=len(y),median=statistics.median(y) if y else None)
        count.update(changed=sum(x['changed_ticks']>0 for x in batch),
                     unchanged_discordant=sum((x['saved'] or x['harmed']) and not x['changed_ticks'] for x in batch))
        stats={k:med([x['delta_'+k] for x in batch if 'delta_'+k in x]) for k in keys}
        if A:
            gain=[x for x in batch if x.get('delta_window_front_arm_mm',-1)>=5]
            count.update(rear_unloaded=sum(x.get('rear_unload_ms') is not None for x in batch),
                         rear_reloaded=sum(x.get('rear_reload_ms') is not None for x in batch),
                         arm_gain5_window=len(gain),
                         arm_gain5_still_fell=sum(bool(x['reason']&1) for x in gain),
                         arm_gain5_still_fell_no_reload=sum(bool(x['reason']&1) and x.get('rear_unload_ms') is not None and
                                                             x.get('rear_reload_ms') is None for x in gain))
            stats['both_fell_delay_ms']=med([x['survival_gain_ms'] for x in batch if x['both_fell']])
            stats['arm_gain5_longest_ms']=med([x['arm_gain5_longest_ms'] for x in batch if 'arm_gain5_longest_ms' in x])
        else:
            count.update({key:sum(x.get(key,False) for x in batch) for key in (
                'trunk_over','com_over','trunk_only','com_only','opposite_at_peak','opposite_since_100','rebound_over_200')})
            count.update(observed_window=sum('trunk_peak' in x for x in batch))
        breakdown[name]=dict(counts=count,stats=stats)
    focus=[x for x in rows if x['world'] in ((379,352,357) if A else (94,95))]
    return dict(plan=plan,replica_gate=r['replica_gate'],arms=breakdown,focus=focus,
        definitions=[
          'Post hoc matched development probes. Shared commands and seeds. Full denominators retained, incomplete windows left blank.',
          'A from release to last valid 500Hz point or 16s. B from stop to release. Timestamps relative to those origins.',
          'A trailing 200ms front COP relative to COM, projected onto heading. Need mean front load >=10N. Paired gain >=5mm on shared windows entirely after fork.',
          'Arm gain window = >=5mm gain over 1.6 to 2.0s after release. Rear loss = 100 consecutive samples under 1N, reload = first 21 consecutive points >=10% nominal weight afterwards. No ordered gait claim.',
          'Tilt15 and arm below 100mm timed on 21st consecutive endpoint. Durations count 2ms per point. Last 500ms summaries are termination-aligned, not common time.',
          'Roll contact impulse integrates foot moments around COM along heading. Force samples precede pose by 0.2ms. Not total angular impulse. L is centroidal angular momentum.',
          'B p is COM momentum along commanded lateral axis at stop. Opposite at peak compares its sign with stop. Sign flips have no deadband. Peak speed = last 101 points.',
          'Deltas are arm minus same-block original, including the replica. Delays for two actual falls only. All-sample survival is truncated at 16s.',
          'No causality or treatment claim for unchanged controls, gate failures, or cases with failed replicas.'])

def main(job,i):
    from p07.common import W,put,revision,now
    head=revision()
    check(job==f'P04-dev-P8-dyn-{i:02d}' and 0<=i<90 and ROOT.name=='MCP-RL-p04-'+head[:12] and
          os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS') and
          (W/(job+'.issued')).read_text().strip()==head,'frozen analysis')
    t=time.perf_counter()
    dest=W/job
    dest.mkdir(exist_ok=False)
    try:
        rows,arms,r,digest=analyze(i)
        summary=pair(rows,arms,r)
        # The arm-level reader has now consumed the delivered recording.
        from p07.cache_pages import busy_files,release
        trace=P/r['id']/'traces.npz'
        if trace.is_file() and (BASE/'P04-release-20261212-d57/complete'/(r['id']+'.json')).is_file():
            summary['cache_advice']=release([trace],busy_files(),False)
        fields=list(dict.fromkeys(k for x in rows for k in x))
        with (dest/'pairs.csv').open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        put(dest/'summary.json',summary)
        doc=dict(status='complete',blocked=False,input_sha=digest,input_source=REV,
                 input_job=r['id'],replica_gate=r['replica_gate'],rows=len(rows),
                 table_sha=sha(dest/'pairs.csv'),summary_sha=sha(dest/'summary.json'),
                 counts={k:v['counts'] for k,v in summary['arms'].items()})
    except Exception:
        doc=dict(status='technical_error',blocked=True,error=traceback.format_exc())
        print(doc['error'],flush=True)
    doc.update(id=job,source=head,block=i,physical=0,positions=0,completed=now(),
               elapsed_s=time.perf_counter()-t,deadline=None,wall_deadline_enabled=False)
    put(dest/'result.json',doc)
    print(job,doc['status'],doc['elapsed_s'],flush=True)

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
