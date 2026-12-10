"""Runtime preflight, atomic pairing and common-cost comparison. Failed queries retain a row."""
import json, os, sys, subprocess, math, shutil
from pathlib import Path
from p01.protocol import check, read, sha, require, head, ROOT, CFG, JOBS, R, H


def site():
    require(__debug__ and head()==os.environ['P01_COMMIT'],'runtime changed')
    require(ROOT.parent==Path('/root/autodl-tmp') and ROOT.name.startswith('MCP-RL-p01-'),'isolated runtime')
    require(not (ROOT/'work/w63').is_symlink() and JOBS.resolve()==JOBS,'shared scratch')
    from p01 import paired
    from w63.next.registry import J
    require(os.environ.get('W61_POOL','/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool')
            =='/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool','shared lease path')
    require(Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/capacity.json').is_file(),'missing shared pool')
    assets = read(ROOT/'experiments/terrain_memory/w63/source-stance-v3/registration.json')['runtime_inputs']
    digests = read(R/'r6-registration.json')['inputs']
    actor = assets['W44_frozen_actors']['A']
    resolved = {'A/014737': Path(actor['checkpoint']), 'W61_weights':Path(assets['PANN_prior']['path']),
                'columns.so':ROOT/'work/w56-r60/columns.so'}
    for k in ('Go2_XML','resolved_identity','original_contract','speed_cap_PANN_weights'):
        resolved['A/'+k] = Path(actor[k]['path'])
    resolved['A/physics'] = ROOT/read(resolved['A/original_contract'])['reuse']['runtime_physics_ppo_and_task_settings']
    for k,p in resolved.items():
        require(sha(p)==digests[k],k)
    # W59 B3 uses W57MaterialObserver M1 in addition to the CPU columns kernel.
    m1 = ROOT/'work/w57-m/material.so'
    m1_sha = sha(m1)
    require(m1_sha == '5024afc3a4226faa112994b0d81582660132e5a33062e4dc51178d690822f8c6', 'W57 M1')
    keys = check()['cases']
    for j,a in keys.items():
        k = a['parent']
        timed = read(R/(k.replace('rv3-value','b1-timed')+'.json'))
        arc = ROOT.parent/'MCP-RL-w63-auto-runtime/work/w63/jobs'/timed['job']
        require(sha(arc/'receipt.json')==timed['receipt_sha256'], '90 ms receipt '+k)
        for b in timed['branches']:
            q = arc/(b['history']+'-0')
            require(sha(q/'result.json')==b['result_sha256'] and
                    read(q/'intervention.json')['robot_control_observation_digest']==b['source_public'],
                    '90 ms result '+k)
        orig = J/k
        require(sha(orig/'receipt.json')==read(R/'b1-timing-admission.json')['evidence'][k]['prior_sha256'],k)
        old = read(orig/'receipt.json')
        require(sha(orig/'split.json')==old['split_sha256'],k)
        p = old['parent']
        require(sha(J/p['registered_job']/'support/registration.json')==p['original_registration_sha256'],k)
    return dict(ok=True,matched_inputs=len(resolved)+1,m1_sha256=m1_sha,archive_branches=2*len(keys),parents=len(keys),protocol_sha256=sha(CFG),
                source=head(),gh_cli=bool(shutil.which('gh')))


def receipt(j):
    a = check()['cases'][j]
    f = JOBS/j/'receipt.json'
    r = read(f)
    require(r['job']==j and r['source_commit']==head() and r['protocol_sha256']==sha(CFG),'identity')
    require(r['parent']==a['parent'] and r['arms']==a['arms'] and r.get('finished'),'not closed')
    expected = [(m,h) for m in a['arms'] for h in H]
    branches = r['branches']
    observed = [(b['mode'],b['history']) for b in branches]
    require(observed==expected[:len(branches)] and len(observed)==r['issued'],'branch ledger')
    for b in branches:
        if b['exit_status']=='physical_result':
            p = f.parent/(b['history']+'-'+str(b['mode']))
            require(b['result_sha256']==sha(p/'result.json') and b['split_sha256']==sha(f.parent/'split.json'),'branch digest')
    complete = (observed==expected and r['status'] in ('observed','observed_with_negatives')
                and all(b.get('matched_public') for b in branches))
    return dict(ok=True,job=j,closed=True,complete=complete,receipt_sha256=sha(f),issued=r['issued'],
                accepted=sum(bool(b['accepted']) for b in branches),physics_steps=r['physics_steps'])


def aggregate():
    totals = []
    counts = dict(registered=22, issued=0, technical=0, physical_results=0,
                  route_complete=0, local_pass=0, accepted=0, unresolved=0,
                  unissued=0, complete_pairs=0, valid_pairs=0)
    material = {}
    for j,c in check()['cases'].items():
        try:
            m = receipt(j)
        except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
            issued = len(list((JOBS/j).glob('*-issued.json')))
            counts['issued'] += issued
            counts['unresolved'] += issued
            counts['unissued'] += 2*len(c['arms'])-issued
            totals.append(dict(job=j,complete=False,issued=issued,error=type(exc).__name__))
            continue
        branches = read(JOBS/j/'receipt.json')['branches']
        counts['issued'] += len(branches)
        counts['unissued'] += len(c['arms'])*2-len(branches)
        for b in branches:
            counts['technical' if b['exit_status']=='technical_interruption' else 'physical_results'] += 1
            for field in ('route_complete','local_pass','accepted'):
                counts[field] += int(b.get(field) is True)
        scores = {}
        for mode in c['arms']:
            pair = [b for b in branches if b['mode']==mode]
            counts['complete_pairs'] += int(len(pair)==2 and all(b['exit_status']=='physical_result' for b in pair))
            if len(pair)==2 and all(b['accepted'] for b in pair):
                counts['valid_pairs'] += 1
                scores[str(mode)] = [b['work_J'] for b in pair]
        q = [b for b in branches if b['mode']==0]
        if '0' in scores and all(b['matched_public'] for b in q):
            scores['90_archive'] = [b['reference_90_J'] for b in q]
            d = [b['reference_90_J']-b['work_J'] for b in q]
            m.update(delta_90_minus_70_J=d,interaction_J=d[0]-d[1],rank_switch=d[0]*d[1]<0)
        if len(scores)>1:
            fixed = min(sum(v) for v in scores.values())
            upper = sum(min(a) for a in zip(*scores.values()))
            m['within_valid_actions_hindsight_pct'] = 100*(1-upper/fixed) if fixed>0 else None
        if 'within_valid_actions_hindsight_pct' in m:
            material.setdefault(c['parent'].split('-')[2],[]).append(m['within_valid_actions_hindsight_pct'])
        m['valid_pairs_J'] = scores
        m['failed_or_absent'] = len(c['arms'])*2-m['accepted']
        totals.append(m)
    avg = {k:sum(v)/len(v) for k,v in material.items()}
    return dict(ok=True,counts=counts,by_material=avg,
                descriptive_valid_action_gain_pct=sum(avg.values())/len(avg) if avg else None,
                all_observed=all(m['complete'] for m in totals),parents=totals,cap=22,
                scope='Report failures first. Hindsight on paired valid actions only. Archive is a separate version.',
                launched_training=0)


if __name__=='__main__':
    arg = sys.argv[1]
    result = site() if arg=='site' else aggregate() if arg=='aggregate' else receipt(arg)
    print(json.dumps(result,allow_nan=False))
