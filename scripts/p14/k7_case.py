"""The first failure record in chronological K7 processing. A case, not an additional cohort."""
from .common import BASE,POOL,PUB,ROOT,sha,read,check,put
from .motion_export import SOURCES,OUT,write
from . import k7, k5, k6, j2, observer_bound
from .certify import github,verify_publication,closed,verify_group
import numpy as np


def case(i=3):
    check(i==3,'fixed case')
    key=k7.job(i);rev=SOURCES['k7']
    w=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    t=POOL/(key+'.json')
    ack=read(w/k7.LABEL/'accepted'/t.name)
    check(ack['source']==rev and ack['result']==sha(w/key/'result.json')and ack['lease']==sha(t),'K7 receipt')
    result=j2.signed(w,rev,key)
    ids=verify_publication(key,rev,sha(t))
    src,files=closed(t)
    check(src==rev and len(ids)==1,'K7 owner')
    proof=read(PUB/'complete'/t.name)['assets'][0]
    live=github('releases/assets/'+str(ids[0]))
    check(live['id']==proof['id']and live['state']=='uploaded'and live['name']==proof['name']
          and live['size']==proof['size'] and live['digest']=='sha256:'+proof['sha256'],'K7 online')
    verify_group(files,proof)
    prior=observer_bound.external(i)
    old=k6.UP/k5.job(i)/'windows.npz';extra=w/key/'additional.npz'
    check(sha(old)==result['base_sha']==prior['windows']and sha(extra)==result['added'],'primary sources')
    ref=next(u for u in prior['sensors']if u['phase_ns']==0 and u['case']=='as_recorded'and u['method']=='force_only')
    passed=ref['first_abs_vz_above_1_s']
    check(passed==45.83 or abs(passed-45.83)<1.e-9,'marker')
    methods=['right','force_only','center_knee','center_pressure','force_pair','force_dwell','force_all','right_pair']
    rows=[]
    with np.load(old)as x,np.load(extra)as y:
        for win in [100,1000]:
            tag='w'+str(win)+'_'
            obs=x[tag+'observed']
            start=obs[:,0]*.002
            parts={'all':np.ones(len(obs),bool),'before':start+win*.002<passed,'after':start>=passed,
                   'crossing':(start<passed)&(start+win*.002>=passed)}
            check(len(obs)==sum(int(p.sum())for name,p in parts.items()if name!='all'),'partition')
            for method in methods:
                u=(y if tag+method in y.files else x)[tag+method]
                r=next(q for q in result['metrics']+prior['metrics']if q['ticks']==win and q['phase_ns']==0
                       and q['method']==method and q['case']=='as_recorded')
                check(len(u)==len(obs)==r['valid'],'length')
                for segment,ok in parts.items():
                    if not ok.any():continue
                    e=u[ok,0]-obs[ok,1];h=u[ok,1:3]-obs[ok,2:4];v=u[ok,3]
                    def rms(a):return float(np.sqrt(np.mean(a**2)))
                    q=dict(trial=i,threshold_s=passed,ticks=win,method=method,interval=segment,
                        windows=int(ok.sum()),rmse=rms(e),max_abs=float(np.max(abs(e))),
                        heading_vector_rmse=rms(np.linalg.norm(h,axis=1)),vertical_rmse=rms(v))
                    if segment=='all':
                        for k in ['rmse','heading_vector_rmse','vertical_rmse']:
                            check(abs(q[k]-r[k])<1.e-9,'window score')
                    rows.append(q)
    write('k7/case-L3.csv',rows)
    put(OUT/'k7/case-source.json',dict(job=key,source=src,asset=ids[0],size=proof['size'],
           digest=live['digest'],url=live['browser_download_url'],record=result['added'],original=result['base_sha']))
    print('L3',len(rows),live['id'],live['size'])


if __name__=='__main__':case()
