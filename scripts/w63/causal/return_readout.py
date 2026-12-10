"""Rerank stored P2 return means only. Never use the subsequent real trajectory to fill missing rollouts."""
import math,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from w63.next.registry import ROOT,OUT,J,now,read,sha,write
from w63.next.route_replay import OLD,NATIVE,yaw,stable_span,pick
from w63.next.route import FAR,TURN,DWELL,END,HEADING_WEIGHT
from w63.causal.return_cost import progress_terms,release_tail_s

def summarize(rs):
    a=np.array([[x['old']['radius'],x['directed']['radius'],x['pace']['radius'],x['combined']['radius']] for x in rs])
    out={k:dict(wait=sum(r[k]['mode']==2 for r in rs),holds_past_window=sum(r[k]['tail']>1e-9 for r in rs),
               no_commit=sum(not r[k]['commit'] for r in rs),
               changed_from_directed=sum(r[k]['mode']!=r['directed']['mode'] for r in rs),
               changed_from_old=sum(r[k]['mode']!=r['old']['mode'] for r in rs),
               mean_tail_s=float(np.mean([r[k]['tail'] for r in rs])),
               mean_gain_vs_old_mm=float(1000*(a[:,0]-a[:,i]).mean()),
               mean_gain_vs_directed_mm=float(1000*(a[:,1]-a[:,i]).mean()))
        for i,k in enumerate(('old','directed','pace','combined'))}
    return dict(searches=len(rs),by_method=out,
        no_commit_free_subset=sum(x['all_committed'] for x in rs),candidates=sum(r['n'] for r in rs),
        no_observed_commit=sum(r['unissued'] for r in rs),pending_holds=sum(r['beyond'] for r in rs))
def run():
    rows=[];source=read(OLD)['P2'];identity=read(NATIVE)['rows'];h=hashlib.sha256()
    for job,ticket in source.items():
        for arm in ['A0C1','A1C1']:
            p=J/job/arm;real=read(p/'result.json');home=np.array(read(p.parent/'support/support-result.json')['home'])[:2]
            assert sha(p/'trajectory.npz')==identity[job+'-'+arm]['sha256']
            actual=np.load(p/'trajectory.npz')['control']
            start=real['query_start_s']
            for serial,d in enumerate(read(p/'c-decisions.json'),1):
                elapsed=round(d['t']-start,6)
                if elapsed<TURN:continue
                tick=round(elapsed/.002);cur=actual[tick].astype(float);assert abs(cur[0]-d['t'])<2.e-6
                initial=float(np.linalg.norm(cur[1:3]-home));Y0=float(abs(yaw(cur)));s0=stable_span(actual[max(0,tick-50):tick+1].astype(float),home)
                means=[]
                for q in sorted((p/'candidate-model'/f'event-{serial:03d}').glob('mean-*')):
                    f=q/'model-prediction.json';m=read(f);r=read(q/'result.json')
                    for file in [f,q/'result.json']:h.update(bytes.fromhex(sha(file)))
                    g=np.load(q/'trajectory.npz')['control'];end=r['query_end_s']
                    assert np.array_equal(g[0,1:38],actual[tick,1:38]) and abs(end-d['t']-.350)<1.e-7
                    assert abs(g[-1,0]-d['t']-.348)<3e-6 and r['query_steps']==1750
                    last=g.astype(float);s1=stable_span(last,home);radius=float(r['home_error_m'])
                    prior=m['score']+r['progress_m']/FAR
                    heading=HEADING_WEIGHT*(abs(float(yaw(last[-1])))-Y0)/math.pi
                    stable=(min(DWELL,s0)-min(DWELL,s1))/END
                    directed=prior+(radius-initial)/FAR+heading+stable
                    events=pick(m['predicted_modes'],'support_commit')
                    tail=release_tail_s(events,end)
                    terms=progress_terms(elapsed,initial,elapsed+.35,radius,tail)
                    means.append(dict(mode=m['option'][0],old=m['score'],directed=directed,pace=directed+terms['late_m']/FAR,
                        combined=directed+terms['penalty'],tail=tail,radius=radius,commit=bool(events),terms=terms))
                winners={k:min(means,key=lambda x:x[k]) for k in ('old','directed','pace','combined')}
                assert winners['old']['mode']==d['selected'][0]
                rows.append(dict(job=job,arm=arm,serial=serial,elapsed=elapsed,n=len(means),all_committed=all(x['commit'] for x in means),
                    unissued=sum(not x['commit'] for x in means),beyond=sum(x['tail']>1e-9 for x in means),**winners))
    total=summarize(rows);earlier=read(OUT/'repair-route-identification.json')['return_phase']
    assert total['searches']==earlier['n'] and total['by_method']['directed']['wait']==earlier['wait_350']
    matched=[r for r in rows if r['all_committed']]
    data=dict(at=now(),input_sha256=h.hexdigest(),cost_sha256=sha(Path(__file__).with_name('return_cost.py')),
        event_planner_sha256=sha(ROOT/'scripts/w63/repair/route_event.py'),all=total,first_3s=summarize([r for r in rows if r['elapsed']<14]),
        all_options_committed=summarize(matched) if matched else None,
        cost='No candidate generation. Old and direction-only scores compared with a remaining-time pace charge, with and without the part of a booked support hold outside 350 ms. Exact recorded radius at 350 ms; heading and stability at 348 ms. Not a physical deadline mask.',
        limitation='Only weighted means under original sample weights. Earlier half-open traces lack continuation through the next effective support. Real outcomes were not substituted. No closed-loop or new execution claim.',
        physical_steps=0,model_extensions=0,new_QP=0,training=0,B3_admitted=False,
        examples=[r for r in rows if r['combined']['mode']!=r['directed']['mode']][:6])
    write(OUT/'causal-return.json',data)
    print(total,data['first_3s'],flush=True)
if __name__=='__main__':run()
