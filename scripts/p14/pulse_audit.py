"""Physical input change before the last admissible observation. Do not count the command as a load."""
from .common import *
from . import p4,z2,p,p5,z
from .report_round import save_csv,write,DEST,difference
import numpy as np
def load(i):
    if i in p.PARENTS:
        record,_=p4.old(i)
        for a in record['rows']:
            if not a['post']:yield a,p4.old_path(i,a)
    else:
        path,r=verified_job(z2.job(i));check(sha(path/'data.json')==r['digest'],'Z2 signed')
        for a in read(path/'data.json')['rows']:
            if a['post']:continue
            folder=p5.ZW/a['source_job']if a['borrowed']else path
            f=folder/(a['key']+'.npz')
            check(sha(f)==a['trajectory_sha256'],'continuation source')
            yield a,f
def measure(i):
    data={}
    for a,f in load(i):
        t=a['event'];k=a['decision'];w=a['watch']
        with np.load(f)as y:
            check(t+4==k and t>0 and w in (0,1),'timing')
            data[a['field'],a['pre']]=(t,w,y['command'][:k],y['patch'][t-1:k].astype(float))
    check(len(data)==12,'pulse bank')
    rows=[]
    for h,a in np.ndindex(4,3):
        t,w,c,x=data[h,a];t0,w0,c0,x0=data[h,0]
        check((t,w)==(t0,w0) and np.array_equal(c[:t],c0[:t]) and np.array_equal(x[0],x0[0]),'matched prior state')
        changes=np.flatnonzero(np.any(c!=c0,axis=1))
        first=2*int(changes[0]-t)if len(changes)else None
        for n in (1,3,4):
            def signal(g):
                u=g[1:n+1]
                return np.array([u[:,4+w].sum()/(.002*n),u[:,8+w].sum()/(.002*n),1000.*(g[n,w]-g[0,w]),
                            u[:,12+w].max(),u[:,16+w].sum()])
            fz,ft,z0,pk,steps=signal(x)
            dfz,dft,dz,dpk,dsteps=signal(x)-signal(x0)
            rows.append(dict(parent=i,field=h,pre=a,watch=w,horizon_ms=2*n,first_cmd_ms=first,
               changed_in_time=bool(first is not None and first<2*n),normal_N=fz,tangent_norm_N=ft,sink_change_mm=z0,
               peak_N=pk,substeps=steps,delta_normal_N=dfz,delta_tangent_norm_N=dft,delta_sink_mm=dz,delta_peak_N=dpk,delta_substeps=dsteps))
    return rows
def report():
    for group,ids in [('p3',p.PARENTS),('z2',z.PARENTS)]:
        data=[r for i in ids for r in measure(i)]
        summary={}
        for a in (1,2):
            for horizon in (2,6,8):
                rows=[r for r in data if r['pre']==a and r['horizon_ms']==horizon]
                section=dict(n=len(rows),changed=sum(v['changed_in_time']for v in rows),measures={})
                for measure_name in ['delta_normal_N','delta_tangent_norm_N','delta_sink_mm','delta_peak_N']:
                    values=np.array([v[measure_name]for v in rows])
                    section['measures'][measure_name]=dict(mean=difference(values.reshape(-1,4).mean(1)),
                        p10_p50_p90=np.quantile(values,[.1,.5,.9]).tolist(),zero=int((values==0).sum()),
                        over_one=int((values>1.).sum()),under_minus_one=int((values< -1.).sum()))
                summary[f'pre{a}_ms{horizon}']=section
                print(group,a,horizon,section['changed'],[tuple(round(w,4)for w in v['p10_p50_p90']) for v in section['measures'].values()][:3])
        save_csv(DEST/group/'pulse.csv',data);write(DEST/group/'pulse.json',summary)
if __name__=='__main__':report()
