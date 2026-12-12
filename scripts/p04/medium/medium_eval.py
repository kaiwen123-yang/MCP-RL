"""Fixed, branch-local k>=65 scoring of medium force models and prior baselines.

The old evaluation module is loaded into a private namespace. Its shared import,
checkpoint hashes and 33-frame protocol are never changed. No P1 or deployment
code runs inside this evaluator.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import transformer_eval as original
from force_data import cache_rows, native, require, save, sha, table

FIRST = 65
BATCH = 512
PIN = 'ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'
SCORER = 'd84efc5d0c956b0169fa18b469cdf83a4a84caf2a00f34158d2c0b339e4dc201'
ROSTER = '63cca1e312c1f122051a59d8117cd77e2d0f7dfe14c516e4b2440db873dc289b'
SPLITS = ('validation', 'stress')
EXPECTED = {'validation': (6,110,244281,176,171,5), 'stress': (11,88,217574,153,150,3)}
METHODS = ('teacher','student','distill')

def _isolated():
    require(sha(original.__file__)==SCORER, 'frozen transformer_eval.py changed')
    spec=importlib.util.spec_from_file_location('_force_common65',original.__file__)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.FIRST==33 and module.BATCH==1024,'unknown inherited scorer')
    module.FIRST=FIRST
    module.BATCH=BATCH
    return module

common=_isolated()
RULES=common.RULES

def predict(net,x,pd,history,device):
    """One isolated branch. Decision k uses x[k-history:k] and delayed pd[k]."""
    require(history in (9,33,FIRST),'unsupported input length')
    return common.predict(net,x,pd,history,device)

def validate_split(s,split):
    require(s['windows']['all']['foot_ticks']==4*s['valid_ticks'],'foot sample count')
    for event in s['events'].values():
        counts=(s['parents'],s['branches'],s['valid_ticks'],event['events'],event['positive'],event['censored'])
        require(counts==EXPECTED[split] and event['observed_no_event']==0,'frozen split drift '+split)
        require(event['positive']==sum(event[k] for k in ('within10','early','late','miss')),'event partition')
        require(event['within10_confirmed_and_sustained']+event['within10_before_truth']+
                event['within10_lost_after_truth']==event['within10'],'within-window partition')
        require(event['within10_without_sustained']<=event['detected_without_sustained'],'support count')

def score(cache,net,method,seed,device,history):
    """In-memory, no output files. Also used for frozen old-weight comparisons."""
    cache=Path(cache);start=time.monotonic()
    require(sha(cache/'manifest.json')==PIN,'unexpected cache')
    require((net is None)==(method in common.BASES),'estimator binding')
    pts=[];ev=[];per=[];branches=[]
    seen=set();keys=hashlib.sha256()
    for m,z in cache_rows(cache,set(SPLITS)):
        identity=(m['split'],m['parent'],m['branch'])
        require(identity not in seen and m['n']>FIRST,'branch identity or observation length')
        seen.add(identity)
        keys.update(json.dumps([*identity,m['clock'],FIRST,m['n']],separators=(',',':')).encode())
        if net is None:
            pred=common.ref_prediction(z,method);pred[:FIRST]=np.nan
        else:
            pred=predict(net,z['x'],z['pd'],history,device)
        require(np.isnan(pred[:FIRST]).all(),'prefix contamination')
        p,e,b=common.per_branch(m,z,pred,method,seed)
        pts.extend(p);ev.extend(e);branches.append(b)
    require(keys.hexdigest()==ROSTER and len(seen)==198,'unexpected scoring roster')
    if net is None:common.regression_check(pts,ev,method)
    out=dict(version='go2-medium-readout-v1',method=method,seed=seed,history=history,
        first_tick=FIRST,batch_limit=BATCH,manifest=PIN,roster_sha256=keys.hexdigest(),
        scorer_sha=sha(__file__),inherited_scorer_sha=SCORER,precision='float32',
        updates=0,new_physics=0,closed_loop=False,stress_role='R2 development stress only',
        label_clock='Decision k>=65: x[k-H:k], delayed pd[k], y[k]. Sustained truth uses 201 samples raw[10*k-201:10*k].',
        event_rule='21 high sampled estimates since lift. Native truth starts after both ID-matched touches. Right censor short follow-up. No lift is not a negative.',
        switch_rule='Gains minus losses vs pd1/pd9 at identical endpoints. Physical requires within10, confirmed by k and sustained at k.')
    for split in SPLITS:
        out[split],rows=common.split_report(pts,ev,split)
        validate_split(out[split],split);per.extend(rows)
    require(sha(cache/'manifest.json')==PIN,'cache drift while reading')
    out['seconds']=time.monotonic()-start
    out=json.loads(json.dumps(out,allow_nan=False,default=native))
    return out,dict(events=ev,parents=per,windows=pts,branches=branches)

def write_score(dest,out,tables):
    dest=Path(dest)
    require(dest.is_dir() and not (dest/'scores.json').exists(),'new score destination required')
    out['tables']={}
    for key,rows in tables.items():
        path=dest/(key+'.csv')
        table(path,rows)
        out['tables'][path.name]=sha(path)
    save(dest/'scores.json',out)
    return out

def evaluate(cache,dest,net,method,seed,device):
    """Return and persist the same JSON-safe result. No training or P1 dependency."""
    from medium_model import HISTORY
    require(HISTORY==FIRST and method in METHODS,'medium registration')
    require(not net.training,'expected eval-mode weights')
    out,records=score(cache,net,method,seed,device,FIRST)
    require(set(out['stress']['events'])==set(RULES),'incomplete readout')
    weights=Path(dest)/'weights.pt'
    if weights.is_file():out['weight_sha']=sha(weights)
    return write_score(dest,out,records)
