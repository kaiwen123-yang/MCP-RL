"""Existing-score probe and a proposed (unreleased) paired design, no model fits.
All files read/written locally in this directory. Requires Python and NumPy.
"""
from pathlib import Path
from itertools import product
from collections import Counter
import json, csv, hashlib
import numpy as np
OUT=Path(__file__).resolve().parent

def read(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def frontier(rows):
    assert len(rows)==1800 and len(rows)%5==0
    for i in range(0,len(rows),5):
        grp=rows[i:i+5]
        assert [int(x['variant']) for x in grp]==[0,1,2,3,4]
        assert len({(x['law'],x['parent'],x['age_s'],x['trace']) for x in grp})==1
    target=np.array([float(r['peak_worst_N'])<=110. for r in rows]).reshape(-1,5)
    p=np.array([float(r['estimate_N']) for r in rows]).reshape(-1,5)
    split=target[:,1:]!=target[:,:1]
    assert split.sum()==27
    def score(cut):
        admit=p<=cut
        diff=target==admit
        return dict(cut_N=float(cut),admit=int(admit.sum()),wrong_admit=int((admit&~target).sum()),
            wrong_block=int((~admit&target).sum()),both_correct=int((diff[:,1:]&diff[:,:1]&split).sum()),
            false_difference=int(((admit[:,1:]!=admit[:,:1])&~split).sum()))
    allcuts=[score(c) for c in np.unique(np.r_[p.ravel(),0.,109.,109.5,109.75,109.9,110.])]
    # The full sample frontier is retrospective. No fitted threshold claimed.
    upper=max(a['both_correct'] for a in allcuts)
    zero=[a for a in allcuts if not a['wrong_admit']]
    assert max(a['both_correct'] for a in zero)==zero[-1]['both_correct']
    dy=(p[:,1:]-p[:,:1])
    signs=np.where(target[:,1:],-1.,1.)
    return dict(unique_cuts=len(allcuts),zero_false_best=zero[-1],first_max_pair=next(a for a in allcuts if a['both_correct']==upper),
            groups=int(len(target)),different_pairs=int(split.sum()),
            correct_direction=int((dy[split]*signs[split]>0).sum()),
            preset=[score(c) for c in (109,109.5,109.75,109.9,110.)]),allcuts

def robust(edges,targets):
    sel=[r for r in edges if r['change100']=='True']
    key=lambda r:(r['law'],r['trace'],r['variant'],r['age_s'])
    G={key(r):float(r['mask_aware_gain_N']) for r in targets if r['mask_aware_winner_changed']=='True'}
    assert len(G)==len(sel)==27 and set(G)==set(map(key,sel))
    return [dict(error_radius_N=tol,distinct_pairs=len(x),
                 retained_opportunity_N_per_goal=sum(G[key(r)] for r in x)/len(targets))
            for tol in (0,.01,.05,.1,.25,.5,1,2,5)
            for x in [[r for r in sel if float(r['robust_distance_N'])>tol]]]

def shear(rows):
    # Seven laws share the B03 original anchors, so retain only one copy.
    v=[x for x in rows if x['law']=='cap_fast' and x['variant']=='0']
    assert len(v)==90 and len(set(x['trace'] for x in v))==15
    assert all(float(x['preload_x'])>0. and x['cheaper_query']=='1' for x in v)
    res=[]
    for age in sorted({float(x['age_s']) for x in v}):
        a=[x for x in v if float(x['age_s'])==age]
        D=np.array([float(x['gap_mJ']) for x in a])
        assert len(a)==15
        # Synthetic equal mirror mixture only. e=sign classification error,
        # p=P(positive coupling); conditioned on observed mirror sign,
        # no direct knowledge of the true sign of beta is assumed.
        for e,p,cost in product((0,.1,.25,.5),(.5,.6,.8,1.),(0.,1.,5.,10.)):
            expected=D.mean()*(1.-2.*e)*abs(2.*p-1)
            res.append(dict(age_s=age,history_sign_error=e,p_positive_beta=p,
                extra_action_cost_mJ=cost,known_gross_mJ=float(D.mean()),
                expected_before_cost_mJ=float(expected),net_over_fixed_mJ=float(expected-cost)))
    return res

def manifest():
    # The proposed conditions are written in advance. No simulation dispatch code.
    # Independent source pulses and matching must be validated before any use.
    # Each row is a new condition, not an independent experimental unit.
    rows=[]
    def add(**kw):
        key=json.dumps(kw,sort_keys=True)
        h=hashlib.sha256(key.encode()).hexdigest()[:16]
        rows.append(dict(condition=h,status='design_only',**kw))
    # Phase 0 = retaining original 3.0 and 4.0 mm controls, new depths
    # sample inside the original interval; do not rerun 5 mm and 6 mm.
    for parent,law,age,variant,z in product(range(4),('cap_slow','dual_a','dual_b','dual_transfer'),
                   (.6,3.,10.),('pressure_A','pressure_B'),(3.,4.,4.25,4.5,4.75)):
        add(line='normal',block=parent,law=law,age_s=age,history=variant,
            query='plate',depth_mm=z,beta='',travel_mm='',direction='',duration_ms=160,
            goals_N='60|100',pair='equal_total_set_kelvin_impulse',threshold_N=110)
    # No assuming the outcome of mirrored preloads. Use direction measured
    # independently from fresh trajectories and split by route before scoring.
    for parent,age,h,beta,sign in product(range(4),(.6,3.,10.),('positive_native','negative_native','no_shear'),
                   (-.25,0.,.25),(-1,1)):
        add(line='shear',block=parent,law='independent_belt',age_s=age,history=h,
            query='slide',depth_mm='',beta=beta,travel_mm=8,direction=sign,duration_ms=160,
            goals_N=100,pair='paired_area_normal_load_slip_magnitude',threshold_N=110)
    assert len(rows)==len(set(r['condition'] for r in rows))==696
    return rows

if __name__=='__main__':
    summary,points=frontier(read('peak_probe.csv'))
    write('cut_frontier.csv',points)
    robust_rows=robust(read('edges.csv'),read('targets.csv'))
    write('robust.csv',robust_rows)
    shear_rows=shear(read('shear.csv'))
    write('shear_value.csv',shear_rows)
    plan=manifest()
    write('next_design.csv',plan)
    result=dict(retrospective_thresholds=summary,stable_pairs=robust_rows,
            design=dict(total=len(plan),by_line=dict(Counter(r['line'] for r in plan)),
             plan_sha256=hashlib.sha256((OUT/'next_design.csv').read_bytes()).hexdigest()),
            new_simulation_steps=0,new_training_updates=0)
    (OUT/'pilot.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

