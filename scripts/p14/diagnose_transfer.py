"""Revisit every saved X error with scored loads and the final saved configuration."""
from .common import *
from . import x,m_speed
from .report_round import DEST,save_csv,write
from collections import Counter
import numpy as np
def analyze(rev):
    m,_=m_speed.plant()
    d=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    stats=[];checks=[]
    for stage in ('factor','transfer','long'):
        for i in x.ROOTS:
            if stage=='long'and i>=16456:continue
            k=x.job(stage,i)
            path,r=verified_job(k)
            check(path==d/k and r['source']==rev and sha(path/'data.json')==r['digest'],'signed X')
            for a in read(path/'data.json')['arms']:
                if a['variant']not in ('b7','stress','aged','M_S2','Y_S2'):continue
                f=path/(a['key']+'.npz')
                check(sha(f)==a['trajectory_sha256'],'trajectory')
                with np.load(f)as z:
                    truth,est=z['truth'],z['estimate']
                    c=z['lifts'];margin=z['checks'][-1,8];state=z['state'][-1]
                    q,v=state[7:19],state[25:37]
                    limits=m.jnt_range[1:]
                    delta=np.stack([q-limits[:,0],limits[:,1]-q],axis=1)
                    j,side=np.unravel_index(delta.argmin(),delta.shape)
                    ends=z['events'][-1]
                    air=z['events'][5*(len(z['state'])-1),3:7]
                    name=m.joint(int(j+1)).name
                    tag=dict(job=k,parent=i,key=a['key'],variant=a['variant'],stage=stage,
                       field=a['scene'],speed=a['speed'],qualified=a['qualified'],stop=a['stop'])
                    for tt in c:
                        t,leg=int(tt[0]),int(tt[1])
                        if tt[7]:continue
                        ids=[leg,3-leg];values=truth[t-2:t+1,ids]
                        fz=values.min(1)
                        bad=fz<14.917486248
                        low=values[-1].sum()<96.963660612
                        check(low or any(bad),'load failure')
                        checks.append(dict(tag,tick=t,leg=leg,previous_interval_agrees=int(tt[8]),minimum=float(fz.min()),
                            fz_sum=float(values[-1].sum()),estimate_sum=float(est[t,4+np.array(ids)].sum()),
                            past_only=bool((bad[0]or bad[1])and not (bad[2]or low)),pair=bool(low),
                            zero=bool(values.min()==0),failed_now=bool(bad[2]or low)))
                    stats.append(dict(tag,motion=a['success'],rmse=a['rmse'],duration=a['ticks']*.002,vel_rmse=a['vxy_rmse'],
                        failed_lifts=a['unverified_lifts'],lifts=len(c),last_gap_ms=int(2*(a['ticks']-c[-1,0]))if len(c)else -1,
                        swing_median_ms=float(np.median(np.diff(c[:,0]))*2)if len(c)>=2 else None,
                        closest_joint=name,upper=bool(side),margin_rad=float(delta[j,side]),v=float(v[j]),
                        airborne=bool(air[j//3]),sample_age_ms=2*((a['ticks']-1)%5+1),min_margin_end=float(margin)))
    out=DEST/'x'
    save_csv(out/'support_errors.csv',checks);save_csv(out/'terminal.csv',stats)
    check(sum(a['failed_lifts']for a in stats)==len(checks),'all failed lifts')
    diag={}
    for key in sorted(set((a['stage'],a['variant'])for a in stats)):
        valid=lambda a:(a['stage'],a['variant'])==key
        grp=[a for a in stats if valid(a)]
        reg=[a for a in grp if a['stop']=='joint_range']
        bad=[a for a in checks if valid(a)]
        med=lambda X,k:float(np.median([a[k]for a in X if a[k] is not None]))if X else None
        diag['/'.join(key)]=dict(n=len(grp),passing=sum(a['qualified']for a in grp),wrong=len(bad),
            past_only=sum(a['past_only']for a in bad),contact_zero=sum(a['zero']for a in bad),
            joint_boundary=len(reg),closest=dict(Counter(a['closest_joint']for a in reg)),upper=sum(a['upper']for a in reg),
            in_air=sum(a['airborne']for a in reg),median_interval_ms=med(grp,'swing_median_ms'),
            median_time_from_lift_at_boundary_ms=med(reg,'last_gap_ms'),vxvy_error=med(grp,'vel_rmse'))
    write(out/'diagnosis.json',diag)
    print(diag)
if __name__=='__main__':analyze(sys.argv[1])
