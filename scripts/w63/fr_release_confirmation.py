"""Check the post-flight observable in sealed queries whose prefix used native causal registration."""
import hashlib
import json
from pathlib import Path
from w63.fr_release_replay import ROOT,OUT,read
from w63.fr_after_clearance import one

def run():
    source=read(OUT/'receipt.json')['observations']
    selected=[];missing=[]
    for family in ('P2-sealed-choice','E-development'):
        for row in source[family]:
            folder=(ROOT/row['path']).parent
            p=folder.parent/'support/registration.json'
            reg=read(p);g=reg.get('observed_footprint')
            if not (g and reg.get('native_measurement_period_s')==.0002 and reg.get('registered_before_first_control_release') and g['registration']=='measured-FR-union-native-interval-v2'):
                missing.append(row['path'])
                continue
            q=one(row)
            q.update(family=family,source_registration_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),native_t_reg=g['t_reg'],
                     version=g['registration'],registered_before_first_control_release=True,
                     frozen_query_reason=read(ROOT/row['path'])['reason'])
            selected.append(q)
    summary={}
    for f in ('P2-sealed-choice','E-development'):
        rows=[r for r in selected if r['family']==f]
        sustained=[r for r in rows if r['first_RR_40ms_onset_s'] is not None and r['first_RR_40ms_onset_s']>=r['earliest_confirmed_flight_s']]
        summary[f]=dict(sealed_native_episodes=len(rows),unique_prefixes=len(set(r['source_prefix_sha256'] for r in rows)),
           source_registered_before_release=len(rows),positive_after_confirmation=sum(r['max_RR_before_other_after_flight_confirmed_fraction']>0 for r in rows),
           sustained_after_confirmation_before_other=len(sustained),case_A=sum(r['case']=='A' for r in sustained),
           case_B=sum(r['case']=='B' for r in sustained),choice_tasks_completed=sum(r['primary_outcome_unchanged'] for r in rows))
    report=dict(summary=summary,rows=selected,non_native_prefixes=missing,new_physics_steps=0,formal_used=0,
                scoring_revision=False,scientific_use='native source registration plus causal after-flight check only; existing choice/revisit outcomes and training eligibility unchanged',
                program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    p=OUT/'native-registration-confirmation.json';tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(p)
    print(json.dumps(summary))
if __name__=='__main__':run()
