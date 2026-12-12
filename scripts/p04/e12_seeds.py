"""Read-only three-seed E12 synthesis. Requires all closed cells and the original dev gate."""
import json
import os
from pathlib import Path

import numpy as np

from p02x.resident import FLAGS, head, read
from p02x.ladder import sha
from p02x.storage import check, now
from p03.cmd_common import digest, save
from p04 import e12_compare as comp, e12_eval as ev, e12_score as score

KEY = 'P04-dev-E12seeds'
SCOPE = dict(
    unit='One frozen training seed. The first seed opened the gate, so separately list the two later seeds. '
         'All three reuse the same ordered scenario panel. Matched commands, shared simulator and '
         'pseudo-random schedule generator mean these are not independent experimental environments.',
    direction='drop minus keep, two-sample average minus instantaneous, interaction is the difference '
              'of drop effects between average and raw. No winner selection. No statistical inference.',
    samples='Per-seed paired factorial means on all scheduled cases for binary fields. '
            'Continuous means require >=160 common complete cases across all four cells. '
            'The edge summaries retain the paired-median scale and the original within-seed diagnostics. '
            'Never infer equivalence from missing or suppressed comparisons.',
    aggregate='Unweighted three-seed median and range only when all three values are available. '
              'Sign counts and later-pair agreement are descriptive. '
              'Identical direction across all three is stricter than agreement of the two later seeds.',
    accounting='12 trained cells including one historical E09 model. 36 evaluation panels include '
               'one historical E11 identity reference. No re-training or simulator invocation here.')


def describe(values):
    check(len(values)==3,'three training seeds')
    observed = [float(v) for v in values if v is not None]
    check(np.isfinite(observed).all(),'nonfinite contrast')
    signs = [int(np.sign(v)) if v is not None else None for v in values]
    later = signs[1] in (-1,1) and signs[1]==signs[2]
    result = dict(values=values,n=len(observed),positive=signs.count(1),negative=signs.count(-1),
                  zero=signs.count(0),missing=signs.count(None),later_pair_same_nonzero=later,
                  same_nonzero_all=bool(later and signs[0]==signs[1]))
    if len(observed)==3:
        result.update(median=float(np.median(observed)),minimum=min(observed),maximum=max(observed))
    return result


def model(arm,seed,expected):
    import torch
    reused = (arm,seed)==('keep_raw',7321)
    path = ev.closed(ev.train.BASE_ID if reused else ev.train.key(arm,seed))
    s = read(path/'start.json')
    r = read(path/'receipt.json')
    checkpoint = path/'update-000512.pt'
    check(r['id']==path.name==s['id'] and r['training_complete'] and s['optimizer_start']==0 and
          s['seed']==seed and s['arm']==('track' if reused else arm) and s['pilot']==False and
          r['update']==512 and r['policy_decisions']==8388608 and r['physics_steps']==838860800 and
          r['optimizer_steps']==16384 and r['actor_delta']>0 and
          sha(checkpoint)==expected==r['checkpoint']['sha256'],'training budget or file drift')
    if reused:
        check(expected==ev.train.BASE_SHA,'baseline model drift')
    else:
        check(s['driver']==sha(Path(ev.train.__file__)) and s['spec']['controls']==ev.train.PROTOCOL,
              'training implementation drift')
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    check(state['update']==512 and state['arm']==s['arm'] and state['seed']==seed and
          state['source_files']==s['source_files'] and
          all(state[k]==r[k]==s[k] for k in ('initial_sha256','schedule_sha256')),'checkpoint identity')
    weights = state['actor']
    names = sorted(weights)
    check(names==['0.bias','0.weight','2.bias','2.weight','4.bias','4.weight'] and
          all(torch.isfinite(v).all().item() for v in weights.values()),'actor tensors')
    check(tuple(weights['0.weight'].shape)==(128,45) and tuple(weights['4.weight'].shape)==(12,128),
          'actor architecture')
    history = [json.loads(line) for line in (path/'progress.jsonl').read_bytes().splitlines()]
    check(len(history)==512 and all(
          (z['update'],z['optimizer_steps'],z['policy_decisions'],z['physics_steps'])
          ==(u,32*u,16384*u,1638400*u) for u,z in enumerate(history,1)),'training ledger gap')
    check(history[-1]['checkpoint']==r['checkpoint'] and history[-1]['totals']==r['totals'],'final row')
    return dict(id=path.name,reused=reused,receipt_sha256=sha(path/'receipt.json'),
                start_sha256=sha(path/'start.json'),history_sha256=sha(path/'progress.jsonl'),
                checkpoint_sha256=expected,actor_sha256=digest(*(weights[k] for k in names)),
                initial_sha256=s['initial_sha256'],schedule_sha256=s['schedule_sha256'],
                totals=r['totals'],first_warning=r['first_warning'],actor_delta=r['actor_delta'])


def summarize(rows):
    panels = {}
    for p in comp.PANELS:
        source = [r['panels'][p] for r in rows]
        factors = {}
        for k in comp.FIELDS:
            samples = [row['factorial'][k] for row in source]
            threshold = 320 if k in comp.BINARY else 160
            factors[k] = dict(common=[z['common'] for z in samples])
            for field in ('drop','average','interaction'):
                factors[k][field] = describe([z[field]['mean'] if z['common']>=threshold else None
                                               for z in samples])
        edges = {}
        for left,right in comp.EDGES:
            edge = left+'__'+right
            edges[edge] = {}
            for k in comp.FIELDS:
                samples = [row['edges'][edge][k] for row in source]
                threshold = 320 if k in comp.BINARY else 160
                values = describe([z['value'] if z['n']>=threshold else None for z in samples])
                values.update(paired=[z['n'] for z in samples],usable=[z['usable'] for z in samples])
                edges[edge][k] = values
        panels[p] = dict(factorial=factors,edges=edges,
                         stops_by_seed={a:[s['counts'][a] for s in source] for a in comp.ARMS})
    return panels


def aggregate():
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'lease')
    rows,proof,actors,counts,hashes = [],{},{},{},{}
    physical = 0
    pin = json.loads(json.dumps(comp.RULE))
    for seed in comp.SEEDS:
        path = ev.closed(comp.key(seed))/'summary.json'
        r = read(path)
        check(r['id']==path.parent.name and r['ok'] and r['seed']==seed and r['rule']==pin
              and r['driver']==sha(Path(comp.__file__)) and len(r['inputs'])==12,'comparison identity')
        if seed==7321:
            check(r['expand_seeds'] and r['next_seeds']==list(comp.SEEDS[1:]),'expansion not enabled')
        else:
            check(not r['expand_seeds'] and not r['next_seeds'],'recursive expansion')
        proof[path.parent.name] = sha(path)
        rows.append(r)
        for arm in comp.ARMS:
            points = set()
            for panel in comp.PANELS:
                score_id = score.key(arm,seed,panel)
                ticket = ev.closed(score_id)/'summary.json'
                check(sha(ticket)==r['inputs'][score_id],'parent hash')
                s = read(ticket)
                check(s['ok'] and s['id']==score_id and s['arm']==arm and s['seed']==seed and
                      s['panel']==panel and s['rule']==score.RULE and
                      s['stops']['n']==320 and s['all384']['n']==384 and
                      s['stops']==r['panels'][panel]['counts'][arm],'panel populations')
                check(s['initial_sha256']==r['initial_sha256'] and
                      s['schedule_sha256']==r['schedule_sha256'],'inconsistent starting conditions')
                check(s['matrix_sha']==hashes.setdefault(panel,s['matrix_sha']),'test matrix changed')
                epath = ev.closed(ev.key(arm,seed,panel))/'summary.json'
                check(sha(epath)==s['parent_sha'],'evaluation identity')
                evaluated = read(epath)
                reuse = (arm,seed,panel)==('keep_raw',7321,'now')
                check(evaluated['ok'] and evaluated['requested']==384 and
                      evaluated['checkpoint']==s['checkpoint'] and
                      evaluated['new_native_steps']==(0 if reuse else 23040000) and
                      evaluated['reused']==(ev.PRIOR if reuse else None),'step ledger')
                physical += evaluated['new_native_steps']
                counts[score_id] = s['all384']
                points.add(s['checkpoint'])
            check(len(points)==1,'multiple actors for timing panels')
            verified = model(arm,seed,points.pop())
            check(verified['initial_sha256']==r['initial_sha256'] and
                  verified['schedule_sha256']==r['schedule_sha256'],'wrong model for seed')
            actors[str(seed)+'-'+arm] = verified
    check(len({r['initial_sha256'] for r in rows})==len({r['schedule_sha256'] for r in rows})==3,
          'seed collision')
    check(len({z['actor_sha256'] for z in actors.values()})==12 and physical==35*23040000,
          'actor reuse or budget mismatch')
    out = ev.OUT/KEY
    out.mkdir(parents=True,exist_ok=False)
    row = dict(id=KEY,source=head(),driver=sha(Path(__file__)),at=now(),ok=True,passed=False,
               seeds=comp.SEEDS,inputs=proof,scope=SCOPE,actors=actors,all384=counts,matrix=hashes,
               panels=summarize(rows),new_training_steps=11*838860800,new_eval_steps=physical,
               evaluation_rows=36*384,scheduled_stops=36*320,updates=0,physics_steps=0,**FLAGS)
    save(out/'summary.json',row)
    print(out.name,'12 actor tensors verified',physical,flush=True)


if __name__=='__main__':
    aggregate()
