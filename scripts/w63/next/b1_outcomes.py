"""Compare the frozen quick and timed RR outcomes at equal query duration. No simulation."""
from pathlib import Path
from statistics import mean,median
from collections import Counter
import numpy as np
from w63.next.registry import J,OUT,read,sha,write,ROOT
from w63.next.admit import RUN,SOURCE
from w63.next.paired_evidence import local

def raw(root,hist,onset,reported):
    branch=root/(hist+'-0')
    split=read(root/'split.json')
    z=read(branch/'result.json')
    t0=round(split['registered_fork_s']*5000)
    assert z['success'] and z['terminal_stability_100ms'] and z['route_returned']
    assert abs(z['query_end_s']-split['absolute_end_s'])<1e-7
    sig=[]
    for path in [root/'common',branch]:
        for p in sorted(path.glob('actuation-*.npz')):
            with np.load(p) as data:sig.append(data['signal'].astype(float))
    a=np.concatenate(sig)
    t=np.rint(a[:,0]*5000).astype(int);assert np.array_equal(t,t0+1+np.arange(120000))
    work=np.abs(a[:,1:13]*a[:,13:25]).sum(1)/5000
    assert abs(work.sum()-reported)<.0005
    k=round(onset*5000)-t0-1
    span=work[k:k+200];early=work[k:k+1750]
    q=[np.load(f/'trajectory.npz')['control'][:,:3].astype(float) for f in [root/'common',branch]]
    positions=np.concatenate(q)
    assert np.array_equal(np.rint(positions[:,0]*500).astype(int),t0//10+np.arange(12000))
    path_m=float(np.linalg.norm(np.diff(positions[:,1:3],axis=0),axis=1).sum())
    return dict(success=z['success'],home_mm=1000*z['home_error_m'],progress_m=z['progress_m'],
        work_J=reported,reintegrated_5kHz_J=float(work.sum()),query_ticks=len(t),first_40ms_J=float(span.sum()),
        first_350ms_J=float(early.sum()),first_11s_J=float(work[:55000].sum()),last_13s_J=float(work[55000:].sum()),
        sampled_path_m=path_m,J_per_sampled_m=reported/path_m,result_sha256=sha(branch/'result.json'))

def group(rows):
    old=mean(r['old']['work_J'] for r in rows);new=mean(r['new']['work_J'] for r in rows)
    def avg(key):return mean(x[key] for x in rows)
    return dict(n=len(rows),old_mean_J=old,new_mean_J=new,delta_J=new-old,ratio_of_means_saving_pct=100*(1-new/old),
        mean_paired_saving_pct=avg('saving_pct'),median_paired_saving_pct=median(x['saving_pct'] for x in rows),
        lower_work=sum(r['delta_J']<0 for r in rows),increased_overlap=sum(r['overlap_delta_pp']>0 for r in rows),
        old_overlap_pct=avg('old_overlap_pct'),new_overlap_pct=avg('new_overlap_pct'),
        delta_first_40ms_J=avg('delta_first_40ms_J'),delta_first_350ms_J=avg('delta_first_350ms_J'),
        delta_first_11s_J=avg('delta_first_11s_J'),delta_last_13s_J=avg('delta_last_13s_J'),
        old_J_per_sampled_m=mean(x['old']['J_per_sampled_m'] for x in rows),new_J_per_sampled_m=mean(x['new']['J_per_sampled_m'] for x in rows))

def compare():
    points=read(OUT/'b1-native.json')
    observations={r['job']:r for r in points['pairs']}
    results=[];unique_steps=0;gates=0;timing=[]
    for job,e in sorted(observations.items()):
        root=RUN/job;r=read(root/'receipt.json')
        old=J/r['parent'];p=read(old/'receipt.json')
        assert r['source_commit']==SOURCE and r['matched_public'] and r['fully_observed_steps']
        assert r['split_sha256']==sha(root/'split.json')==e['split_sha256']
        s=read(root/'split.json');ref=read(old/'split.json')
        for k in ['robot_integration_state_sha256','treated_cell_keys','registered_fork_s','fork_s']:assert s[k]==ref[k]
        unique_steps+=r['physics_steps'];timing.append(r['finished'])
        for b in r['branches']:
            h=b['history'];prior=next(x for x in p['branches'] if x['history']==h and x['mode']==0)
            loc=next(x for x in e['observed'] if x['history']==h);assert loc['accepted']
            assert b['accepted'] and not b['hard_rows']['bad_ticks'];gates+=b['hard_rows']['rows']
            assert sha(root/(h+'-0')/'result.json')==b['result_sha256']
            pair={}
            for label,q,w in [('old',old,prior['work_J']),('new',root,b['work_J'])]:
                measurement=local(q/(h+'-0'),s['pre_action_public']['target'])
                assert measurement==loc['prior' if label=='old' else 'new']
                pair[label]=raw(q,h,measurement['first_s'],w)
                pair[label+'_overlap_pct']=100*measurement['mean_overlap_40ms']
            pair['overlap_delta_pp']=pair['new_overlap_pct']-pair['old_overlap_pct']
            for key in ('work_J','first_40ms_J','first_350ms_J','first_11s_J','last_13s_J'):
                pair['delta_'+('J' if key=='work_J' else key)]=pair['new'][key]-pair['old'][key]
            pair.update(job=job,material=r['material'],seed=r['seed'],history=h,saving_pct=-100*pair['delta_J']/prior['work_J'])
            results.append(pair)
    by=lambda key:{str(k):group([r for r in results if r[key]==k]) for k in sorted(set(x[key] for x in results))}
    histories=by('history');parents=by('job');materials=by('material')
    improved=[r for r in results if r['overlap_delta_pp']>0]
    effects={k:mean(v['mean_paired_saving_pct'] for n,v in parents.items() if f'm{k}-' in n) for k in materials}
    pooled=mean(effects.values());assert abs(pooled-100*mean(read(OUT/'b1-paired.json')['material_cluster_effects'].values()))<1e-10
    info=dict(protocol='W63 B1 timed quick vs frozen quick, A only, development, four parents and three material clusters',
        source=SOURCE,all_results_by=max(timing),success=dict(quick=sum(x['old']['success'] for x in results),timed=sum(x['new']['success'] for x in results),paired=len(results)),
        denominators=dict(new_physics_including_shared_acquisition_once_per_parent=unique_steps,paired_query_ticks_per_version=120000*len(results),checked_WBC_rows=gates,
            extra_physics_from_analysis=0,extra_solver_calls=0,training_updates=0),
        conventions='Work = 0.2 ms times sum of absolute joint torque times poststep velocity, per joint. Both versions use exactly 24 s from registration including common continuation. First 40/350 ms start at each own qualifying RR onset. First 11 and last 13 s use the shared route clock. Travel uses the stored 500 Hz XY samples. Positive delta_J costs more; positive saving_pct costs less.',
        all=group(results),equal_material_saving_pct=pooled,material_saving_pct=effects,by_history=histories,by_parent=parents,
        posthoc_increased_overlap_only=group(improved),rows=results,
        interpretation='No additional task successes. Opposite changes on loaded and fresh ground. A post-hoc subset with increased overlap is descriptive, not a policy estimate. Ground-state replacement does not establish planner information value. Three material clusters cannot support a general 5% benefit.')
    return info
if __name__=='__main__':
    d=compare();write(ROOT/'work/auto/b1-outcomes.json',d)
    print(d['all'],d['denominators'],d['equal_material_saving_pct'])
    for h,x in d['by_history'].items():print(h,x)
    print('improved only',d['posthoc_increased_overlap_only'])
