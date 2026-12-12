"""Frozen two-case E600 audit. No plant, policy, solver settings or controller changes.

Timing is in force-evaluation ticks, 0.2 ms. The signed-load comparison replays
one bounded allocator at a fixed observed state. Its targets are not WBC
solutions, issued commands, or measured outcomes of the alternative actions.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import os
import subprocess
import traceback

import numpy as np

from .cdaudit import read, put, sha, ensure, tick, FLAGS, LEGS

ROOT = Path(__file__).resolve().parents[2]
OLD = Path('/root/autodl-tmp/MCP-RL-p02x-a6abc1fd87f6')
CASES = {
    'combined_A_E600': ('235584fc8e2f97ac597fa85565c0bf12c3d08fff92c573d2a7714e9c0ad09f19',1184,1425),
    'delay_bias_B_E600': ('b31a9cd2bb003a3b5467ca22248874eb38ed2e7192f55b12d1a1c39b25d184be',1253,2393),
}
THRESHOLD = 10.
RHOS = (-.05, 0., .05)
FIELDS = ('time plan_call mpc_force force measured_grf active_wbc_contact confirmed_contact load_bearing_contact '
          'w59_request_id w59_preference_active w59_requested_wbc_force w62_transfer_weights w62_caps_N '
          'w62_allocation_G required_wrench preload_normal_lower mapped_u w63_observation_time w63_application_time').split()
PROTOCOL = dict(
    physical_clock='5 kHz force evaluation, post-integration index one higher',
    empty='all 125 samples in the first >=10 N stage at index >=4 are below 1 N',
    first='first horizon published on or after lift (up to 20 ms), after macro selection',
    legal_prior='last horizon strictly before the next macro request sampled at the present lift',
    execution='verified port committed[t+1] = issued[t] during delay; WBC forces are references, not ground truth',
    replay='first preference-active observation within the same request, fixed required wrench and W62 constraints',
    target='minimize squared error of two vertical allocation targets to the recorded pair load or its forecast',
    perturbation='largest uniform independent per-foot N error retaining the winner, fixed allocation vectors',
    relevance='order sensitivity in the recorded nominal state only; future eligibility time is retrospective',
    rho=RHOS, risk='no alternative closed-loop outcome on these E600 traces', new_physics=0, trained=0, passed=False,
    **FLAGS)


def ticks(t):
    return np.rint(np.asarray(t,dtype=float)*5000).astype(np.int64)


def quant(x):
    if not len(x):
        return None
    return dict(n=len(x), mean=float(np.mean(x)), p10_p50_p90_p95=np.percentile(x,[10,50,90,95]).tolist())


def files(folder, pattern, fields, inventory):
    blocks = []
    for f in sorted(folder.glob(pattern)):
        inventory[str(f)] = sha(f)
        with np.load(f) as z:
            blocks.append({k:z[k] for k in fields})
    ensure(blocks, pattern)
    return {k:np.concatenate([b[k] for b in blocks]) for k in fields}


def load(name, target):
    dig,ns,_ = CASES[name]
    job = OLD/'work/p02x'/('L7_'+name+'.json')
    info = read(job)
    receipt = OLD/'work/w63/jobs'/info['job']/'receipt.json'
    r = read(receipt)
    d = Path(r['raw'])
    z = d/'w55-f'
    native = Path(r['native_result'])
    conf = receipt.parent/'execution-contract.json'
    ensure(sha(native)==dig==r['native_sha256']==info['native_sha256'], 'native digest')
    ensure(sha(conf)==r['contract_sha256'] and r['passed'] and r['physics_steps']==3000000,'stage identity')
    data = read(native)
    m = read(z/'manifest.json')
    ensure(m['legs']==list(LEGS) and data['physical_columns'][32:42:3]==['grf_'+k+'_z' for k in LEGS], 'foot order')
    cfg = m['config']
    ensure(cfg['mpc']['dt_s']==.025 and cfg['mpc']['intervals']==14 and cfg['mpc']['replan_s']==.02, 'MPC grid')
    ensure(cfg['w62']['perturbation']['command_delay_ticks']==1, 'unexpected lag')
    inventory = {str(p):sha(p) for p in (job,receipt,native,conf,d/'trajectory.npz',z/'manifest.json',
                                         z/'contact-events.jsonl',z/'handover-requests.jsonl')}
    with np.load(d/'trajectory.npz') as h:
        times = ticks(h['time'])
        phase = h['phase']
        qtarget = h['q_target']
        replans = h['phase_replan'] | (np.arange(len(times))%10==0)
    ensure(np.array_equal(times,np.arange(300001)*10), 'feedback clock')
    events = [json.loads(line) for line in (z/'contact-events.jsonl').open()]
    swings = [e for e in events if e['kind']=='liftoff_committed']
    records = [json.loads(line) for line in (z/'handover-requests.jsonl').open()]
    requests = {tick(x['sample_time_s']):x for x in records if x['stage']=='request'}
    decisions = {x['decision_id']:x for x in records if x['stage'] in ('executed','censored')}
    ensure(len(swings)==ns and len(requests)==len(decisions)==ns+1, 'request coverage')
    ensure(all(x['macro_action']==[0.,.05,0.] and not x['sampled'] for x in requests.values()), 'not nominal')
    status(target,name,'physical')
    block = []
    for item in data['chunks']:
        if item['stream']!='physical':
            continue
        f = d/Path(item['path']).name
        inventory[str(f)] = sha(f)
        ensure(inventory[str(f)]==item['sha256'],'native packet hash')
        with np.load(f) as h:
            val = h['physical']
        index = len(block)*150000+np.arange(len(val))
        ensure(np.array_equal(ticks(val[:,0]),index) and np.array_equal(ticks(val[:,1]),index+1),'physical time')
        block.append(val[:,32:42:3].astype(float))
    raw = np.vstack(block)
    ensure(raw.shape==(3000000,4) and np.isfinite(raw).all(), 'physical sample gap')
    status(target,name,'horizons')
    h = files(z,'w62-horizons-*.npz',['time','planned_force'],inventory)
    clock = ticks(h['time'])
    ensure(len(clock)==m['mpc_calls'] and np.array_equal(clock,times[replans]), 'replan mismatch')
    forecast = h['planned_force'][:,:,:,2].copy()
    status(target,name,'ports')
    port = files(z,'w63-port-*.npz','time mapped issued committed applied'.split(),inventory)
    ensure(np.array_equal(ticks(port['time']),times),'port alignment')
    delayed = phase != 0
    committed = port['issued'].copy()
    committed[1:][delayed[1:]] = port['issued'][:-1][delayed[1:]]
    bias = np.array(cfg['w62']['perturbation']['position_bias_rad'])
    checks = dict(queue_error_rad=float(np.abs(committed-port['committed']).max()),
                  bias_error_rad=float(np.abs(port['applied']-port['committed']-delayed[:,None]*bias).max()),
                  trajectory_error_rad=float(np.abs(qtarget-port['applied']).max()))
    mapped = port['mapped']
    del port, committed, qtarget
    status(target,name,'controls')
    c = files(z,'control-*.npz',FIELDS,inventory)
    checks['mapped_error_rad'] = float(np.abs(c['mapped_u']-mapped).max())
    ensure(max(checks.values())<1e-10, 'command provenance')
    ensure(np.array_equal(ticks(c['time']),times) and np.array_equal(ticks(c['w63_observation_time']),times),
           'control observation')
    ensure(np.array_equal(ticks(c['w63_application_time']),times+10*delayed), 'application time')
    ensure(np.array_equal(c['plan_call'],np.searchsorted(clock,times,'right')), 'plan index')
    put(target/(name+'-inputs.json'),inventory,True)
    return raw, c, phase, clock, forecast, requests, decisions, swings, m, checks


def score_order(candidates, pair):
    """Exact L-infinity distance to nearest two-coordinate squared-loss tie plane."""
    loss = np.sum((candidates-pair)**2,axis=1)
    winner = int(np.argmin(loss))
    distance = []
    for i in range(len(loss)):
        if winner==i:
            continue
        sensitivity = 2*np.sum(abs(candidates[winner]-candidates[i]))
        distance.append(float((loss[i]-loss[winner])/sensitivity) if sensitivity>1e-10 else 0.)
    margin = min(distance)
    return dict(target_pair_N=pair, winner=winner if margin>1e-6 else None,
                radius_N=margin, squared_loss_N2=loss)


def rank(c, t, legs, mass, cfg, raw, clock, plan, first, prior):
    from w62_common import allocate
    # Freeze the original wrench and current local inequalities for all three calls.
    # No hypothetical state, MPC, WBC, contact gate or physical rollout is inferred.
    def solution(rho):
        offset = np.zeros((4,3))
        offset[legs,2] = rho*mass*9.81*np.array([1.,-1.])
        return allocate(c['mpc_force'][t],c['required_wrench'][t],c['w62_allocation_G'][t],
                        c['w62_transfer_weights'][t],c['preload_normal_lower'][t],c['w62_caps_N'][t],
                        cfg['force_pyramid_slope'],mass*9.81,offset,cfg['qp'])[0]
    solutions = np.array([solution(rho) for rho in RHOS])
    error = np.max(abs(solutions[1]-c['w59_requested_wbc_force'][t]))
    ensure(error<1e-6, 'nominal allocation did not reproduce')
    a = solutions[:,legs,2]
    at = tick(c['w63_application_time'][t])
    row = dict(tick=t*10, application_tick=at, nominal_max_error_N=float(error), candidates_N=a,
               preference_span_N=float(np.max(np.ptp(a,axis=0))), scores={})
    for key,k in [('available',prior), ('post_lift',first), ('updated',int(c['plan_call'][t])-1)]:
        ix = (at-clock[k])//125
        if 0<=ix<14:
            row['scores'][key] = score_order(a,plan[k,ix,legs])
    for key,b in [('WBC',c['force'][t,legs,2]),('hold2',raw[at:at+10,legs].mean(0)),
                  ('hold20',raw[at:at+100,legs].mean(0)),('sensed',c['measured_grf'][t,legs,2])]:
        row['scores'][key] = score_order(a,b)
    return row


def foot(j, first, clock, plan, raw, control):
    f = plan[first,:,j]
    ix = np.flatnonzero((np.arange(14)>=4)&(f>=THRESHOLD))
    if not len(ix):
        return None
    a = int(ix[0])
    begin = int(clock[first]+125*a)
    t = np.arange(begin,begin+125)
    p = np.searchsorted(clock,t,'right')-1
    revised = plan[p,(t-clock[p])//125,j]
    obs = t//10
    z = raw[t,j]
    shifted = raw[t+10,j]
    latest = control['mpc_force'][obs,j,2]
    ref = control['force'][obs,j,2]
    # The queue delays this WBC solution by 2 ms. A second comparison
    # shifts the chosen control row back one tick at fixed physical time.
    aligning = control['force'][obs-1,j,2]
    return dict(leg=LEGS[j], stage=a, tick=begin, prior_N=float(f[a]),
          empty=bool(np.max(z)<1.), empty_2ms=bool(np.max(shifted)<1.),
          latest_under10=bool(revised[0]<10), rolling_under10=bool(revised.mean()<10),
          prior_abs=float(np.abs(z-f[a]).mean()), updated_abs=float(np.abs(z-revised).mean()),
          latest_mpc_abs=float(np.abs(shifted-latest).mean()), delayed_WBC_abs=float(np.abs(shifted-ref).mean()),
          revised_10N_on_empty_samples=int(np.sum((z<1)&(revised>=10))),
          mpc_10N_on_empty_samples=int(np.sum((shifted<1)&(latest>=10))),
          WBC_10N_on_empty_samples=int(np.sum((shifted<1)&(ref>=10))),
          WBC_10N_fixed_clock=int(np.sum((z<1)&(aligning>=10))),
          effective_pair_samples=int(control['w59_preference_active'][obs].sum()),
          initial_empty_impulse_Ns=float((z<1).sum()*f[a]/5000),
          revised_empty_impulse_Ns=float(revised[z<1].clip(min=0).sum()/5000),
          WBC_empty_impulse_Ns=float(ref[shifted<1].clip(min=0).sum()/5000))


def analyze(name, target):
    raw,c,phase,clock,plan,requests,decisions,swings,m,checks = load(name,target)
    status(target,name,'allocation')
    rows, legs_all, errors = [], [], []
    for i, event in enumerate(swings):
        at = tick(event['time_s'])
        issued = requests[at]
        number = issued['decision_id']
        response = decisions[number]
        legs = issued['incoming_pair']
        ensure(set(LEGS[j] for j in legs)==set(event['legs']), 'incoming diagonal')
        earliest = int(np.searchsorted(clock,at))
        ensure(clock[earliest]-at<=100 and earliest>0 and clock[earliest]+1760<=len(raw), 'missing first horizon')
        stop = tick(response['actual_liftoff_s']) if response['stage']=='executed' else len(raw)
        t = np.arange(at//10,stop//10)
        use = t[(c['w59_request_id'][t]==number)&c['w59_preference_active'][t]]
        measures = [foot(j,earliest,clock,plan,raw,c) for j in legs]
        ensure(all(measures), 'unplanned contact stage')
        legs_all.extend(measures)
        # Preserve each real handover, including the censored tail. A request
        # is sampled before force planning, even on a same-tick replan.
        row = dict(id=number, phase=int(phase[at//10]), lift_tick=at, legs=legs,
                   nominal_due_tick=tick(issued['nominal_due_s']), stage=response['stage'],
                   next_lift_tick=stop if response['stage']=='executed' else None,
                   gate_blocks=response.get('gate_blocks',{}), prior_tick=int(clock[earliest-1]),
                   initial_tick=int(clock[earliest]), eligible_ticks=len(use), legs_audit=measures,
                   any_early_empty=any(v['empty'] for v in measures),
                   first_effective_application_tick=tick(c['w63_application_time'][use[0]]) if len(use) else None)
        if len(use):
            k = int(use[0])
            ensure(np.all(c['active_wbc_contact'][k,legs]) and np.all(c['load_bearing_contact'][k,legs]) and
                   np.all(c['confirmed_contact'][k,legs]), 'preference mask')
            try:
                row['allocation'] = rank(c,k,legs,m['model_mass_kg'],m['config'],raw,clock,plan,earliest,earliest-1)
            except Exception:
                errors.append(dict(id=number,traceback=traceback.format_exc()))
        if response['stage']=='executed':
            row['nominal_wait_ms'] = (stop-row['nominal_due_tick'])/5
            row['same_gate_tick'] = response['reason']=='same_gate_tick'
            row['ramp_changed'] = response['transfer_fraction_changed']
        rows.append(row)
    # All non-initial delayed holds, including contacts outside the first 25 ms.
    # Exclude the terminal diagnostic command and the last pending unexecuted command.
    ii = np.flatnonzero(phase[:-2]!=0)
    actual = raw.reshape(-1,10,4)[ii+1]
    full = {}
    for key in ('mpc_force','w59_requested_wbc_force','force'):
        desired = c[key][ii,:,2]
        mask = desired>=10.
        silent = actual.max(1)<1.
        mismatch = mask & silent
        total = int(mask.sum())
        full[key] = dict(leg_holds=int(mask.size), requested_10N=total,
                         physically_empty=int(mismatch.sum()), below10_mean=int((mask&(actual.mean(1)<10)).sum()),
                         empty_fraction=float(mismatch.sum()/total) if total else None,
                         on_preference=int((mismatch & c['w59_preference_active'][ii,None]).sum()),
                         silent_reference_Ns=float(desired[mismatch].sum()*.002))
    put(target/(name+'-rows.json'),rows,True)
    if errors:
        put(target/(name+'-errors.json'),errors,True)
    empty = [f for f in legs_all if f['empty']]
    ensure(len(empty)==CASES[name][2], 'mother audit denominator mismatch')
    def component(key):
        return sum(f[key] for f in legs_all)
    def total(key):
        return sum(bool(f[key]) for f in legs_all)
    first = dict(legs=len(legs_all), empty=len(empty), shifted_empty=component('empty_2ms'),
             first_retracted=sum(x['latest_under10'] for x in empty),
             average_retracted=sum(x['rolling_under10'] for x in empty),
             empty_with_active_preference=sum(bool(x['effective_pair_samples']) for x in empty),
             residual_legs={k:total(k) for k in ('revised_10N_on_empty_samples','mpc_10N_on_empty_samples',
                                                'WBC_10N_on_empty_samples','WBC_10N_fixed_clock')},
             residual_empty_only={k:sum(bool(f[k]) for f in empty) for k in
                                  ('revised_10N_on_empty_samples','WBC_10N_fixed_clock')},
             total_Ns={k:component(k) for k in ('initial_empty_impulse_Ns','revised_empty_impulse_Ns','WBC_empty_impulse_Ns')},
             mae_N={k:component(k)/len(legs_all) for k in ('prior_abs','updated_abs','latest_mpc_abs','delayed_WBC_abs')})
    closed = [r for r in rows if r['stage']=='executed']
    allocations = [r['allocation'] for r in closed if 'allocation' in r]
    result = dict(case=name, checks=checks, controls=len(phase), plans=len(clock), physical=len(raw),
        swings=len(rows), sampled_requests=len(requests), unique_macro_actions=1, matched_nonzero_actions=0,
        simultaneous_next_request=len(rows), initial_strictly_after=sum(r['initial_tick']>r['lift_tick'] for r in rows),
        closed_successors=len(closed), censored=len(rows)-len(closed),
        same_gate_tick=sum(r['same_gate_tick'] for r in closed), transfer_changed=sum(r['ramp_changed'] for r in closed),
        nominal_wait_ms=quant([r['nominal_wait_ms'] for r in closed]),
        with_preference=sum(bool(r['eligible_ticks']) for r in closed),
        first_active_ms=quant([(a['tick']-r['lift_tick'])/5 for r in closed if (a:=r.get('allocation'))]),
        allocation_errors=len(errors), nominal_error_N=max((a['nominal_max_error_N'] for a in allocations),default=None),
        preference_span_N=quant([a['preference_span_N'] for a in allocations]),
        first_stage=first, all_delayed_holds=full, cohorts={})
    for tag, cohort in [('all',closed),('any_early_empty',[r for r in closed if r['any_early_empty']]),
                        ('no_early_empty',[r for r in closed if not r['any_early_empty']])]:
        scores = [r['allocation']['scores'] for r in cohort if 'allocation' in r]
        block = dict(successors=len(cohort), recovered=len(scores), comparisons={},
                     nominal_wait_ms=quant([r['nominal_wait_ms'] for r in cohort]))
        for view in ('available','post_lift','updated','WBC','sensed','hold2'):
            for ref in ('hold2','hold20'):
                if view==ref:
                    continue
                pairs = [(s[view],s[ref]) for s in scores if view in s and ref in s]
                valid = [(a,b) for a,b in pairs if a['winner'] is not None and b['winner'] is not None]
                diff = [(a,b) for a,b in valid if a['winner']!=b['winner']]
                block['comparisons'][view+'_vs_'+ref] = dict(covered=len(pairs), unique=len(valid), changed=len(diff),
                  robust={str(level):sum(min(a['radius_N'],b['radius_N'])>level for a,b in diff) for level in (1,3,5)})
        result['cohorts'][tag] = block
    put(target/(name+'.json'),result,True)
    return result


def status(out,case,stage):
    put(out/'status.json',dict(case=case,stage=stage,pid=os.getpid(),**FLAGS))


def main(out):
    ensure(os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0', 'shared W61 lease required')
    out.mkdir(parents=True,exist_ok=True)
    for rel, expected in [('scripts/w62_common.py','3f2e5c4aed3ea58f9c628183b0dac0956ba16319b6f8b23e0c71d5b83f81a69f'),
                          ('scripts/s1_w59_f_backend.py','a286ccc1723bdcec84b86787d071d56166dcd388af63be43a4c55ef903827fdc')]:
        ensure(sha(ROOT/rel)==expected, 'source drift')
    meta = dict(PROTOCOL, source=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
    put(out/'issued.json',meta,True)
    results = {}
    for name in CASES:
        try:
            results[name] = analyze(name,out)
        except Exception:
            results[name] = dict(error=traceback.format_exc())
    ok = all('error' not in r and not r['allocation_errors'] for r in results.values())
    put(out/'summary.json',dict(meta,ok=ok,cases=results),True)
    report = dict(ok=ok, passed=False, completed=sum('error' not in r for r in results.values()),
                  state='done' if ok else 'review', summary=str(out/'summary.json'), **FLAGS)
    put(out/'status.json',report)
    print(json.dumps(report))
    return 0 if ok else 1


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--out',type=Path,required=True)
    raise SystemExit(main(args.parse_args().out.resolve()))
