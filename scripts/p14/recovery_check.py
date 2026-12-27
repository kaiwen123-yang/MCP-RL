"""Read the four signed recovery traces independently of queue-summary scheduling."""
from .common import *
from . import k8 as m, j2
from .motion_export import SOURCES,write,OUT
import numpy as np


def main():
    rev=SOURCES['k8'];w=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    d=read(w/m.LABEL/'status.json')
    check(d['source']==rev and d['registry']==sha(m.REG),'source')
    items=[]
    for i in m.IDS:
        k=m.job(i);a=read(w/m.LABEL/'accepted'/(k+'.json'))
        check(d['tasks'][k]['stage']=='done'and a['source']==rev and
              a['result']==sha(w/k/'result.json')and a['lease']==sha(POOL/(k+'.json')),'signed record')
        v=j2.signed(w,rev,k)
        x=m.k6.UP/m.k5.job(i)/'windows.npz';y=w/k/'switch.npz'
        prior=m.donor.external(i)
        check(sha(x)==prior['windows']==v['source_windows'] and sha(y)==v['trace'],'identity')
        check(v['first']==round(m.inherited(prior)['first_abs_vz_above_1_s']/.002),'activation')
        with np.load(x)as data,np.load(y)as trace:
            obs=data['w100_observed']
            for lag in m.CFG['delays']:
                start=v['first']+1+lag
                z=[t for t in v['details']if t['wait_ticks']==lag]
                check(len(z)==4 and len({t['prefix_sha']for t in z})==1 and
                    all(t['first']==v['first']and t['activation']==start for t in z),'common prefix')
                valid=obs[:,0]>=start
                src=obs[valid]
                for name in m.CFG['modes']:
                    q=data['w100_force_only'][valid]if name=='baseline'else trace['from'+str(lag)+'_'+name]
                    check(q.shape==(len(src),4),'length')
                    residual=q[:,1:4].copy()
                    residual[:,:2]-=src[:,2:4]
                    errors=np.linalg.norm(residual,axis=1)
                    for bound in m.LEVELS:
                        r,=[u for u in v['scores']if (u['wait_ticks'],u['method'],u['bound'])==(lag,name,bound)]
                        b=m.score(src[:,0],errors,start,bound)
                        check(all(r[k]==val or isinstance(val,float)and abs(r[k]-val)<1.e-10 for k,val in b.items()),'score')
                        items.append(dict(record=i,trigger_s=.002*v['first'],activation=start,
                          window_source=v['source_windows'],
                          trace=v['trace'],**r))
    check(len(items)==120,'panel')
    write('k8/recovery-check.csv',items)
    print('K8',len(items),'scores across',len(m.IDS),'signed records')


if __name__=='__main__':
    main()
