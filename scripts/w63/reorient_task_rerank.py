"""Change only the return-distance term on an archived, same-state set of validated mode representatives."""
from pathlib import Path
import numpy as np
from w62.motion.world import read,save
from w63.reorient_task import DirectedRoute

ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/'work/w63/jobs'
ID='reorient-C-return-common-candidates-v1'

def case(folder):
    source=folder/'support/registration.json'
    q=folder/'A0C1'
    if not source.is_file():return dict(job=folder.name,reason='source_not_yet_available')
    reg=read(source);start=reg['native_fork_point_s'];turn=start+11.
    # The predetermined first planner evaluation entirely within the return phase.
    # Fixed-action eligibility depends solely on complete, already sealed prediction originals.
    event=None
    for p in sorted(q.glob('candidate-model/event-*/decision.json')):
        if read(p)['t']>=turn-1.e-8:
            event=p;break
    if event is None:return dict(job=folder.name,reason='no_sealed_return_decision')
    dec=read(event);phase=event.parent;choice=np.asarray(dec['selected'][2]);m=dec['selected'][0]
    by_mode={}
    for cp in sorted(phase.glob('candidate-*/model-prediction.json')):
        by_mode.setdefault(read(cp)['option'][0],[]).append(cp)
    candidates=[group[0] if len(group)==1 else phase/f'mean-{mode}'/'model-prediction.json'
                for mode,group in sorted(by_mode.items())]
    if not candidates or any(not p.exists() for p in candidates):return dict(job=folder.name,reason='no_mode_representatives',time=dec['t'])
    home=np.asarray(read(folder/'support/support-result.json')['home'])[:2];records=[]
    # Each successful representative has its pre-command root pose at the same initial tick.
    # Remove the common initial goal distance from every cost for interpretability.
    with np.load(candidates[0].parent/'trajectory.npz') as z:
        start_xy=z['control'][0,1:3].astype(float)
    home0=float(np.linalg.norm(start_xy-home))
    # The registered 0.70 m outward requirement is fixed across all options. Recover
    # achieved progress from the measured real trace only up to the decision tick.
    real=q/'trajectory.npz'
    if not real.is_file():return dict(job=folder.name,reason='outer_trajectory_not_sealed',time=dec['t'])
    with np.load(real) as z:realrows=z['control'];past=realrows[realrows[:,0]<=dec['t']+2.e-6]
    peak=float(past[:,1].max()-home[0]);route=DirectedRoute(home)
    before=route.remaining(start_xy,True,peak)
    for path in candidates:
        pred=read(path);r=read(path.parent/'result.json')
        if pred['steps']!=1750 or pred['error'] is not None:continue
        after=float(r['home_error_m'])+2*max(0.,route.length-max(peak,r['progress_m']))
        # Keep the original work, slip, duration and published material forecast untouched.
        new=pred['score']+r['progress_m']/.70+(after-before)/route.length
        records.append(dict(id=path.parent.name,original_option=pred['option'],old_score=pred['score'],
                     new_score=new,old_progress_reward=-r['progress_m']/.70,new_route_term=(after-before)/route.length,
                     home_error_at_end_m=r['home_error_m'],work_J=r['absolute_work_J'],slip_m=r['slip_m'],
                     material_compatibility=pred['material_compatibility'],prediction_steps=pred['steps']))
    if not records:return dict(job=folder.name,reason='no_physical_model_completed',time=dec['t'])
    old=min(records,key=lambda r:(r['old_score'],r['original_option'][0]))
    new=min(records,key=lambda r:(r['new_score'],r['original_option'][0]))
    # Old search may select a singleton candidate from a mode with no validated mean.
    # Do not count a match unless the *same action*, not just the mode, is present.
    reproduced=old['original_option']==dec['selected'] and dec['disposition']=='best_validated_discrete_option'
    return dict(job=folder.name,case=reg['initialization']['case'],source_prefix=reg['parent_support_sha256'],
                time_s=dec['t'],actual_return_began_s=turn,start_xy=start_xy,home_xy=home,start_home_error_m=home0,
                measured_peak_before_decision_m=peak,old_mode=m,old_choice_reproduced=reproduced,
                new_mode=new['original_option'][0],changed=(m!=new['original_option'][0]) if reproduced else None,
                new_minus_old_predicted_terminal_distance_m=new['home_error_at_end_m']-old['home_error_at_end_m'],
                options=records,real_decision=str(event),reason='full_common_mode_representatives' if reproduced else 'incomplete_representation')
def main():
    rows=[case(STORE/f'p2-ac-m{m}-s{s}-{c}') for m in range(630801,630805) for s in (63091,63092) for c in 'AB']
    matched=[r for r in rows if r.get('old_choice_reproduced')]
    out=STORE/ID;out.mkdir(exist_ok=True,parents=True)
    save(out/'receipt.json',dict(id=ID,status='complete_snapshot',assigned=16,old_choice_reproduced=len(matched),
        changed_first_return_choice=sum(r['changed'] for r in matched),rows=rows,physics_steps=0,predictor_steps=0,
        endpoint='0.35s previously predicted body-to-home distance; no causal claim for subsequently choosing a different option in the real plant',
        held_fixed=['all previously revalidated mode-specific weighted means','M1/CPU predictor','hard bounds','work','time','slip','material term'],
        formal_used=0))
if __name__=='__main__':main()
