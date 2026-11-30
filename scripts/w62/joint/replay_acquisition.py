"""Replay the measured observer on the two B0 development windows at their actual handover instants."""
import argparse
import json
from pathlib import Path

import numpy as np
from s1_w57_material import W57MaterialObserver

ROOT=Path(__file__).resolve().parents[3]
BASE=Path('/root/autodl-tmp/MCP-RL-w59')
MOTION=BASE.parent/'MCP-RL-w62-motion/work/w62/motion'
RID='tm-s1-go2-local-readiness-r12'


def observe(case,gap):
    f=ROOT/'experiments/tm02/r2-multihistory.json'
    parameters=json.loads(f.read_text())['reference_material']['parameters']
    origin=f'w59-b3-{case.lower()}-original-e30-a01'
    conf=json.loads((BASE/'outputs/terrain_memory/simulation'/RID/'jobs'/origin/'execution-contract.json').read_text())
    obs=W57MaterialObserver(parameters,BASE/conf['resources']['pann_weights_path'],mode='M1')
    raw=MOTION/f'w62-b0-dev-v1-{case}';score=json.loads((raw/'query/result.json').read_text())
    start=score['query_start_s']
    phases=json.loads((raw/'query/b0-decisions.json').read_text())
    decisions={round(r['time_s']/.002):r for r in phases if r['time_s']>=start}
    exposures=[];enabled=False
    for part in ('support','query'):
        node=raw/part
        for foot_file,plant_file in zip(sorted(node.glob('material-*.npz')),sorted(node.glob('actuation-*.npz'))):
            with np.load(foot_file) as z:foot=z['foot']
            with np.load(plant_file) as z:plant=z['signal']
            for k in range(0,len(foot),10):
                t=float(foot[k,0])
                obs.observe(t,foot[k,6:18].reshape(4,3),foot[k,18:30].reshape(4,3))
                tick=round(t/.002)
                if tick in decisions:
                    h=obs.history((60,-7))
                    src,release=h['source_load_time_s'],h['release_time_s']
                    accepted=(h['last_owner']==1 and not h['loaded'] and src is not None and src>=start-1e-8
                              and release is not None and release>=src and gap[0]<=t-release<gap[1])
                    enabled=bool(enabled or accepted)
                    exposures.append(dict(t=t,eligible_release=bool(accepted),planner_would_be_active=enabled,
                        source_time=src,release_time=release,observed_owner=h['last_owner'],observed_loaded=h['loaded']))
                for i in range(k,k+10):
                    obs.completed(foot[i,0],foot[i,1],foot[i,6:18].reshape(4,3),foot[i,18:30].reshape(4,3),
                                  plant[i,25:37].reshape(4,3)[:,2])
    return dict(case=case,gap=gap,queried_events=len(exposures),active_events=sum(s['planner_would_be_active'] for s in exposures),
        first_activation_s=next((s['t'] for s in exposures if s['planner_would_be_active']),None),
        source=str(raw),input_fields=['5kHz measured sole xyz','foot velocity','actual normal GRFs','actual decision times'],
        truth_evaluated_plant_pair=score['history']['pairs'],ledger=exposures)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);a=p.parse_args()
    ans=dict(new_substeps=0,fit_updates=0,support='Replayed original W62 5kHz observations; the original B0 path is unchanged',
             conditions=[observe('A',(0.,3.)),observe('B',(6.,16.))])
    a.out.write_text(json.dumps(ans,indent=2)+'\n')
