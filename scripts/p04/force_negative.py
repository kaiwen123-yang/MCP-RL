"""Frozen force readouts on P1, plus a separate R2 administrative-censoring recount."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
from collections import defaultdict, Counter
from pathlib import Path
from math import ceil
import hashlib

import numpy as np
import torch
from p02x.resident import POOL
from p02x.storage import now
from p04.force_job import ROOT, g, job, head
from p04.force_timing import verify_job
from force_data import read, save, table, sha, require, cache_rows, load_branch, FIRST
from force_model import deterministic, load_network, predict
from force_score import timing, ref_prediction, event_summary


DIAGONALS = ((0,3),(1,2))
RULES = dict(
    scope='Frozen R1-trained methods. P1 is a related development set. Only shadow scoring on observed trajectories. '
          'No modification of a controller, timing, sensor, or policy. Reused control targets may carry GRF information.',
    event='First two post-release native swing pairs. The original 201 raw samples above 10% body weight '
          'after both ID-matched touchdowns define the 40 ms event. Retain the original counts. Additionally '
          'censor an event without sufficient observable follow-up. No missing lift is treated as a negative.',
    windows='At k, compare the 5 kHz minimum over raw indices 10k-201 through 10k-1 to 10% body weight per foot. '
            'Require all 21 estimates from k-20 through k on the 500 Hz clock to exceed or equal the threshold. '
            'The 2 ms control measurement and 0.2 ms physics endpoint need not coincide.',
    fixed='Last pre-release sample per diagonal. After each of the first two actual swings, the first decision '
          'at least 40 ms after the later touchdown. Require full observation before the next same-pair swing. '
          'Absent contacts or insufficient observation produce missing or censored rows, never synthetic negatives.',
    difficult='Per branch and diagonal, after release, require both feet currently at threshold on both force '
              'clocks. For each class choose the complete 40 ms window with minimum absolute threshold margin, '
              'earliest tie. Negative means at least one intervening drop. Positive means a continuous run. '
              'Labels used for retrospective selection only. Windows can overlap and are correlated. '
              'Missing classes are not imputed. These conditional errors do not estimate population rates.',
    gate='Replace only the 65% body-weight pair-sum test at observed post-release ticks. Keep stance, '
         'confirmation, native load latch, solved forces, release, residuals, transfer and due bits unchanged. '
         'An estimate cannot grant a swing when another condition fails. Distinguish unbound and committed '
         'native lifts. Subsequent observed vetoes after a first disagreement are not closed-loop outcomes.',
    statistics='Report branch counts, confusion counts and parent-equal conditional rates. Sibling windows and '
               'repeated seeds are not independent parents. Missing, structurally absent, and censored are separate.')


def bindings(cache):
    runs = {}
    for method,seed in g.commands():
        tag = g.location(ROOT,method,seed).name
        path = verify_job(tag,tag+'/scores.json')/tag
        rec = g.verify(cache,path,method,seed)
        net = None
        if method in g.LEARNED:
            net,w = load_network(path/'weights.pt','cpu')
            require(w['method']==method and w['seed']==seed and w['manifest']==sha(cache/'manifest.json'),
                    'weights and dataset')
        runs[tag] = (method,net,rec,path)
    require(len(runs)==15,'expected three analytic and twelve learned methods')
    return runs


def estimates(runs,z):
    for tag,(method,net,_,_) in runs.items():
        if net is None:
            yield tag,'median',ref_prediction(z,method)[:,:,1]
        else:
            result = predict(net,z['x'],z['pd'],'cpu')
            yield tag,'median',result[:,:,1]
            yield tag,'lower_q10',result[:,:,0]


def censor(m,e):
    """Conservative event-level sensitivity. Never reinterpret an under-observed endpoint as absent."""
    if e['censored']:
        return 'original_censored'
    if e['end']-e['lift']<21:
        return 'fewer_than_21_observations_from_lift'
    if e['truth_ms'] is not None:
        return ''
    if e['last_touch_ms'] is None:
        return 'no_observed_bilateral_touchdown'
    first = m['release']+ceil(e['last_touch_ms']/2)
    return 'less_than_40ms_after_touch' if first+20>=e['end'] else ''


def event_rows(m,tag,rule,pred,owners):
    ids = dict(parent=m['parent'],branch=m['branch'],method=tag)
    for e,old in zip(m['events'],timing(m,pred,ids,rule)):
        reason = censor(m,e)
        yield dict(old, owner=owners[e['ordinal']-1], followup_samples=e['end']-e['lift'],
                   physical_budget_ms=2*(e['end']-e['lift']), censor_reason=reason, old_state=old['state'],
                   state='censored' if reason else old['state'],
                   error_ms=None if reason else old['error_ms'])


def by_method(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['method']+'/'+row['rule']].append(row)
    return grouped


def r2_recount(cache,runs,out):
    outcomes = []
    n = 0
    for m,z in cache_rows(cache,{'stress'}):
        n+=1
        for tag,rule,pred in estimates(runs,z):
            outcomes.extend(event_rows(m,tag,rule,pred,['R2_recorded']*len(m['events'])))
    require(n==88,'R2 denominator')
    summary = {}
    for key,rows in by_method(outcomes).items():
        tag,rule = key.split('/')
        old = runs[tag][2]['stress']['events'][rule]
        original = Counter(e['old_state'] for e in rows)
        require(len(rows)==old['events']==153 and all(original[s]==old[s] for s in
                ('spurious','negative','miss','early','late','within10','censored')), 'R2 score mismatch')
        changes = [e for e in rows if e['old_state']!=e['state']]
        require(len(changes)==1 and changes[0]['parent']=='R2-06' and changes[0]['branch']=='long-original'
                and changes[0]['ordinal']==2 and changes[0]['physical_budget_ms']==30, 'R2 identity')
        corrected = event_summary(rows)
        require(corrected['positive']==150 and corrected['censored']==3 and corrected['observed_no_event']==0,
                'R2 correction')
        summary[key] = dict(original=dict(original),corrected=corrected,changes=changes)
    require(len(summary)==27,'R2 readout count')
    table(out/'r2_events.csv',outcomes)
    save(out/'r2_recount.json',dict(branches=n,rows=summary))
    return summary


def candidates(m,z,raw):
    """Build the challenge set before evaluating any estimator on the branch."""
    n,b,th = m['n'],m['release'],m['threshold']
    require(len(raw)>=(n-1)*10 and n>FIRST,'missing raw force')
    # The window ending at tick k contains both endpoints of a 40 ms interval.
    first = FIRST+20
    k = np.arange(first,n)
    windows = np.lib.stride_tricks.sliding_window_view(raw,201,axis=0)[10*k-201]
    margin = windows.min(2)-th
    require(np.array_equal(margin>=0,z['sustained'][k].astype(bool)),'raw endpoint indexing')

    def describe(kind,pair,t,ordinal=0,reason=''):
        row = dict(parent=m['parent'],branch=m['branch'],probe=kind,ordinal=ordinal,
                   pair='+'.join(map(str,pair)),threshold_N=th,k=t,status=reason)
        if reason:
            return row
        if t<first or t>=n:
            return dict(row,status='censored_insufficient_history_or_tail')
        idx = list(pair)
        minimum = float(margin[t-first,idx].min())
        return dict(row,status='observed',from_release_ms=2*(t-b),min_margin_N=minimum,
                    label=bool(minimum>=0),current_raw_min_N=float(raw[t*10-1,idx].min()),
                    current_measured_min_N=float(z['y'][t,idx].min()),
                    window_sha=hashlib.sha256(raw[t*10-201:t*10,idx].tobytes()).hexdigest())

    rows = []
    for pair in DIAGONALS:
        rows.append(describe('pre_release',pair,b-1))
        idx = list(pair)
        current = (raw[10*k-1][:,idx].min(1)>=th)&(z['y'][k][:,idx].min(1)>=th)
        v = margin[:,idx].min(1)
        for positive,name in [(False,'hard_negative'),(True,'hard_positive')]:
            eligible = np.flatnonzero((k>=b)&current&((v>=0)==positive))
            if len(eligible):
                chosen = int(k[eligible[np.argmin(abs(v[eligible]))]])
                rows.append(describe(name,pair,chosen))
            else:
                why = 'censored_no_followup' if n<=b else 'no_eligible_window'
                rows.append(describe(name,pair,None,reason=why))
    for e in m['events']:
        when = e['last_touch_ms']
        t = None if when is None else b+ceil((when+40)/2)
        reason = 'censored_no_bilateral_touch' if when is None else (
                 'censored_before_anchor' if t>=e['end'] else '')
        rows.append(describe('touch_plus_40ms',e['pair'],t,e['ordinal'],reason))
    return rows


def probe_rows(probes,tag,rule,pred):
    for r in probes:
        if r['status']!='observed':
            continue
        t = r['k']
        pair = [int(i) for i in r['pair'].split('+')]
        window = pred[t-20:t+1,pair]
        require(window.shape==(21,2) and np.isfinite(window).all(),'incomplete prediction')
        positive = bool(np.all(window>=r['threshold_N']))
        yield dict(r,method=tag,rule=rule,predicted=positive,
                   pred_min_N=float(window.min()),outcome=('t' if positive==r['label'] else 'f')+('p' if positive else 'n'))


def confusion(rows):
    counts = Counter(x['outcome'] for x in rows)
    per_parent = defaultdict(Counter)
    for r in rows:
        per_parent[r['parent']][r['outcome']]+=1
    def macro(a,b):
        values = [z[a]/(z[a]+z[b]) for z in per_parent.values() if z[a]+z[b]]
        return dict(parents=len(values),mean=float(np.mean(values)) if values else None)
    return dict(n=len(rows),parents=len(per_parent),unique_force_windows=len({r['window_sha'] for r in rows}),
                **{k:counts[k] for k in ('tp','fp','tn','fn')},fpr=macro('fp','tn'),fnr=macro('fn','tp'))


def gates(m,doc,gate,meas):
    n,b = m['n'],m['release']
    t0 = doc['window'][0]
    tick = np.arange(n)
    require(gate.shape==(n,16) and np.array_equal(np.rint(500*gate[:,0]),t0+tick),'P1 gate timestamps')
    pair = gate[:,1:3].astype(int)
    actual = gate[:,6:].astype(bool)
    limit = .65*m['threshold']/.1
    require(np.allclose(meas[tick[:,None],pair].sum(1),gate[:,3],atol=1.e-6,rtol=0.)
            and np.array_equal(actual[:,3],gate[:,3]>=limit),'P1 handover force identity')
    base = (tick>=b)&actual[:,[0,1,2,4,5,6,7,8,9]].all(1)
    allowed = base&actual[:,3]
    lifts = [e for e in doc['contacts'] if e['kind']=='liftoff_committed'
             and round(500*e['time_s'])>=doc['window'][1]]
    observed = {round(500*e['time_s'])-t0:e for e in lifts if round(500*e['time_s'])-t0<n}
    require(np.array_equal(np.flatnonzero(allowed),list(observed)), 'P1 gate does not reproduce observed lifts')
    return pair,limit,base,allowed,lifts,observed


def gate_row(m,tag,rule,pred,protocol):
    pair,limit,base,allowed,lifts,observed = protocol
    force = pred[np.arange(len(pair))[:,None],pair].sum(1)
    require(np.isfinite(force[base]).all(),'gate without eligible inputs')
    replacement = base&(force>=limit)
    veto = allowed&~replacement
    relaxed = replacement&~allowed
    first = np.flatnonzero(veto|relaxed)
    return dict(parent=m['parent'],branch=m['branch'],method=tag,rule=rule,candidates=int(base.sum()),
                recorded=int(allowed.sum()),unobserved_terminal_lifts=len(lifts)-len(observed),
                unbound=sum(e['commit_id'] is None for e in observed.values()),
                rejected_by_pair_sum=int((base&~allowed).sum()),would_allow=int(relaxed.sum()),
                would_veto=int(veto.sum()),veto_unbound=sum(int(veto[i]) for i,e in observed.items() if e['commit_id'] is None),
                first_disagreement_ms=2*(int(first[0])-m['release']) if len(first) else None,
                first_type=('would_allow' if relaxed[first[0]] else 'would_veto') if len(first) else 'equal')


def gate_summary(rows):
    fields = ('candidates','recorded','unobserved_terminal_lifts','unbound','rejected_by_pair_sum',
              'would_allow','would_veto','veto_unbound')
    return dict(branches=len(rows),first=dict(Counter(x['first_type'] for x in rows)),
                **{k:sum(x[k] for x in rows) for k in fields})


def sources():
    for i in range(8):
        name = f'P04-dev-P1-{i:02d}'
        ticket = read(POOL/'jobs'/(name+'.json'))
        require(ticket['state']=='ended' and ticket['exit_code']==0,'open P1 parent '+name)
        path = Path(ticket['runtime'])/'work/p04/P1'/f'parent-{i:02d}'
        state = read(path/'result.json')
        require(state['id']==name and state['planned']==8 and len(state['rows'])+state['unissued']==8,
                'P1 parent record')
        yield i,path,state


@torch.inference_mode()
def run():
    require(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','W61 lease')
    deterministic(0,'cpu')
    torch.set_num_interop_threads(1)
    parents = list(sources())
    cache = verify_job('prepare','cache/manifest.json')/'cache'
    runs = bindings(cache)
    out = ROOT/'work/p04'/job('negative-r1')
    out.mkdir(parents=True,exist_ok=False)
    meta = dict(id=out.name,source=head(),driver_sha=sha(Path(__file__)),started=now(),rules=RULES,
                offline=True,updates=0,new_physics=0,manifest=sha(cache/'manifest.json'),
                methods={tag:dict(scores_sha=sha(p/'scores.json'),weight_sha=s.get('weight_sha'))
                         for tag,(_,_,s,p) in runs.items()})
    prior=POOL/'jobs'/(job('negative')+'.json')
    old=read(prior)
    require(old['state']=='ended' and old['exit_code']!=0,'old ticket not closed')
    log=(Path(old['runtime'])/'work/p04'/(job('negative')+'.log')).read_text()
    require("multiple values for keyword argument 'rule'" in log,'failure mismatch')
    save(out/'recovery.json',dict(original=old,original_sha=sha(prior),error=log[-1250:],
         remedy='Pass rule once to timing(). Original score call failed on the first branch.',new_training=0))
    save(out/'issued.json',meta)
    corrected = r2_recount(cache,runs,out)
    print('R2 administrative censoring verified for',len(corrected),'readouts',flush=True)
    traces,all_probes,answers,events,gate_checks = [],[],[],[],[]
    for i,path,state in parents:
        for card in state['spec']['cards']:
            for arm in state['spec']['arms']:
                name = card+'-'+arm
                key = dict(parent=f'P1-{i:02d}',branch=name,card=card,arm=arm,
                           route=state['spec']['route'],medium=state['spec']['medium'],entry=state['spec']['entry'],
                           parent_result_sha=sha(path/'result.json'))
                item = state['rows'].get(name)
                if item is None or item.get('technical_error') or not item.get('clock_sha256'):
                    traces.append(dict(key,status='unissued' if item is None else 'technical_error'))
                    continue
                p = path/name
                doc = read(p/'result.json')
                par = read(path/'parent.json')
                require(par['stamp']['ticks']==doc['window'][0] and doc['arm']==arm and doc['duration']==card,
                        'P1 time origin')
                with np.load(p/'trajectory.npz',allow_pickle=False) as archive:
                    n = len(archive['control'])
                if n<=FIRST:
                    traces.append(dict(key,status='censored_no_history',n=n))
                    continue
                # Same schema as R2. Reuse the loader's independent 5 kHz event verification.
                m,z = load_branch(p,par,sha(path/'parent.json'),item,'stress')
                m['parent'] = key['parent']
                with np.load(p/'signals.npz',allow_pickle=False) as sig:
                    raw = sig['raw_fz']
                    gate = gates(m,doc,sig['gate'][:n],sig['measured'][:n])
                owners = [('unbound' if e['commit_id'] is None else
                           'new_commit' if e['commit_tick']>=doc['window'][1] else 'inherited') for e in gate[4]]
                require(len(m['events'])==min(2,len(owners)), 'P1 event coverage')
                probes = candidates(m,z,raw)
                traces.append(dict(key,status='scored',n=n,completed=m['completed'],release=m['release'],
                                   result_sha=m['result'],trajectory_sha=m['trajectory'],clock_sha=m['clock'],
                                   lifts=len(owners),events=len(m['events']),unbound=owners.count('unbound')))
                all_probes.extend(probes)
                for tag,rule,pred in estimates(runs,z):
                    answers.extend(probe_rows(probes,tag,rule,pred))
                    events.extend(event_rows(m,tag,rule,pred,owners))
                    gate_checks.append(gate_row(m,tag,rule,pred,gate))
        print('P1 parent',i,'registered slots',len(traces),flush=True)
    require(len(traces)==64 and len(gate_checks)==27*sum(t['status']=='scored' for t in traces),
            'P1 denominator')
    artifacts = {'branches':traces,'windows':all_probes,'predictions':answers,'events':events,'gate':gate_checks}
    for name,rows in artifacts.items():
        if rows:
            table(out/(name+'.csv'),rows)
    by_gate, by_prediction, by_event = map(by_method,(gate_checks,answers,events))
    scored = {}
    for key,checks in by_gate.items():
        panel = by_prediction.get(key,[])
        trials = by_event.get(key,[])
        scored[key] = dict(gate=gate_summary(checks),timing=event_summary(trials),
                           new_commit=event_summary([e for e in trials if e['owner']=='new_commit']),
                           probes={kind:confusion([r for r in panel if r['probe']==kind])
                                   for kind in ('pre_release','touch_plus_40ms','hard_negative','hard_positive')})
    counts = {kind:dict(Counter(r['status'] for r in all_probes if r['probe']==kind))
              for kind in sorted({r['probe'] for r in all_probes})}
    files = {p.name:sha(p) for p in out.iterdir() if p.is_file()}
    save(out/'summary.json',dict(meta,ok=True,finished=now(),planned=len(traces),
         status=dict(Counter(r['status'] for r in traces)),no_post_release_lift=sum(r.get('lifts')==0 for r in traces),
         probes=counts,R2=corrected,results=scored,artifacts=files))
    save(out/'receipt.json',dict(id=out.name,source=meta['source'],proof=str(out/'summary.json'),
                                 sha256=sha(out/'summary.json'),offline=True))


if __name__=='__main__':
    run()
