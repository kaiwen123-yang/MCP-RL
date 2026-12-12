"""P04 E12 matched 2x2 contrasts and predeclared developer-only expansion rule."""
import os
import sys
from pathlib import Path

import numpy as np

from p02x.resident import FLAGS, head, read
from p02x.storage import now, check
from p02x.ladder import sha
from p03.cmd_common import save
from p04 import e12_eval as ev, e12_score as score

ARMS = ev.train.ARMS
PANELS = ev.PANELS
SEEDS = ev.train.SEEDS
EDGES = (('keep_raw','drop_raw'),('keep_avg','drop_avg'),('keep_raw','keep_avg'),('drop_raw','drop_avg'))
BINARY = ('fall','directed_dense_joint','switch_complete')
BEHAVIOR = (*BINARY,'post_position_m')
AUX = ('ctrl_share','force_share','ctrl_amp','force_amp','post_J_m','post_work_J')
FIELDS = (*BEHAVIOR,*AUX)
THRESHOLDS = dict(fall=.05,directed_dense_joint=.05,switch_complete=.05,post_position_m=.020,
                  ctrl_share=.10,force_share=.10,ctrl_amp=.20,force_amp=.20,post_J_m=.20,post_work_J=.10)
RELATIVE = dict(ctrl_amp=.005,force_amp=1.,post_J_m=1.,post_work_J=1.)
RULE = dict(
    version=1,purpose='Development resource allocation only. Not a significance claim or model selection.',
    seeds=list(SEEDS),arms=list(ARMS),edges=list(EDGES),panels=list(PANELS),
    design='Fresh matched training within each seed. Existing keep_raw/7321 reused. '
           'Expand both additional seeds across all four cells together, or neither. '
           'No score from 7422 or 7523 can open the gate retrospectively.',
    estimands='Directed right minus left, 320 scheduled stops per panel. Failure rates are unconditional. '
              'switch_complete means at least one ordered switch within the first second after release '
              'and completion through 12 s. Progress uses projected position increments in that first second. '
              'J/m uses absolute joint work in that second and requires at least half requested travel. '
              'Spectra use [0.2,1.2) s after release on paired complete trials. '
              'ctrl_amp is 12-axis RMS of 50 Hz target Nyquist coefficients. '
              'force_amp is the Euclidean norm of the four 500 Hz mode RMS values at 25 Hz.',
    thresholds=THRESHOLDS,relative_floors=RELATIVE,
    bounds='Maximum 3 x 4 training cells, including one reused E09 run. 12 x 3 commands panels, '
           'including one reused E11 panel. No optional seed selection. Missing continuous values remain '
           'missing. The absence of a continuous comparison is never treated as a zero difference.',
    dependence='Completion, survival and progress are related. Only use work per metre as corroboration '
               'when absolute work also differs in the same direction on those same eligible pairs. '
               'No endpoint is an independent statistical replication of another endpoint.',
    pairing='Binary effect = mean paired difference across 320. Require >=8 net-changing draw blocks '
            'with >=2/3 of changing blocks agreeing in sign. Continuous effects = paired median differences '
            'across common complete trials, relative for amplitudes and work using max(abs(left),floor). '
            'Require >=160 pairs and median agreeing in >=20 of 32 draw blocks. Each index appears '
            'in ten related stop strata. Blocks and panels are dependent, not training replicates.',
    replication='An edge effect must reach the threshold in now and at least half that magnitude threshold '
                'with the same sign in either lag30 or straight. A half-effect uses 0.5 and 0.25 respectively. '
                'Each qualifying combination must occur on the same edge and same secondary panel.',
    expand='Expand for one full behavior effect plus replicated spectral or work evidence, '
           'two distinct behavior half-effects, or a replicated catastrophic fall-rate change '
           '>=25 percentage points now and >=12.5 points on a second panel. Spectral corroboration '
           'requires same-sign changes in both target and force shares or in both amplitudes. '
           'Spectral or work differences alone cannot open a gate. A failed panel is not evidence.',
    fallback='If no edge qualifies, stop the 3-seed extension and revisit matched physical-duration '
             'frequency/bandwidth testing. Preserve original closed tickets.')


def key(seed):
    return 'P04-dev-E12compare-'+str(seed)


def extract(d):
    row = read(d/'summary.json')
    check(row['id']==d.name and row['ok'] and row['rule']==score.RULE and
          all(sha(d/k)==h for k,h in row['files'].items()),'score drift')
    with np.load(d/'cases.npz') as z:
        x = dict(z)
    with np.load(d/'e11_signal_cases.npz') as z:
        check(np.array_equal(x['world'],z['world']),'signal pair')
        x['ctrl_amp'] = z['late__ctrl_rms25']
    x.update(switch_complete=(x['post_switch_count']>0)&x['full'],
             ctrl_share=x['late__ctrl_frac25'],force_share=x['late_force_share_25'],
             force_amp=np.linalg.norm(x['late_mode_25_rms'],axis=1))
    check(len(x['world'])==320 and np.array_equal(np.bincount(x['draw']),np.full(32,10)),
          'draw blocks')
    return row,x


def effect(a,b,k):
    u,v = a[k].astype(float),b[k].astype(float)
    valid = np.isfinite(u)&np.isfinite(v)
    binary = k in BINARY
    if binary:
        check(valid.all(),'missing binary')
    else:
        valid &= a['full']&b['full']
        if k=='post_work_J':
            valid &= np.isfinite(a['post_J_m'])&np.isfinite(b['post_J_m'])
    diff = v-u
    if k in RELATIVE:
        diff = diff/np.maximum(np.abs(u),RELATIVE[k])
    n = int(valid.sum())
    reduce = np.mean if binary else np.median
    value = float(reduce(diff[valid])) if n else None
    blocks = []
    for j in range(32):
        take = valid&(a['draw']==j)
        if take.any():
            blocks.append(float(reduce(diff[take])))
    signed = np.sign(blocks)
    sign = int(np.sign(value)) if n else 0
    agree = int((signed==sign).sum()) if sign else 0
    changed = int((signed!=0).sum())
    usable = (changed>=8 and 3*agree>=2*changed) if binary else (n>=160 and agree>=20)
    item = dict(n=n,scheduled=len(u),missing=len(u)-n,value=value,observed_blocks=len(blocks),
                changed=changed,agree=agree,usable=usable)
    if binary:
        item.update(left_only=int((diff<0).sum()),right_only=int((diff>0).sum()),
                    both=int(((u==1)&(v==1)).sum()),neither=int(((u==0)&(v==0)).sum()))
    return item


def pair(a,b):
    check(all(np.array_equal(a[k],b[k]) for k in ('world','stop','restart','draw','group')),
          'evaluation pairing')
    return {k:effect(a,b,k) for k in FIELDS}


def replicated(base,second,k,mult=1.):
    a,b = base[k],second[k]
    if not (a['usable'] and b['usable']):
        return False
    threshold = mult*THRESHOLDS[k]
    return bool(abs(a['value'])+1.e-12>=threshold and abs(b['value'])+1.e-12>=threshold/2.
                and a['value']*b['value']>0)


def gate(base,second):
    full = [k for k in BEHAVIOR if replicated(base,second,k)]
    half = [k for k in BEHAVIOR if replicated(base,second,k,.5)]
    aux = []
    if (replicated(base,second,'post_J_m') and replicated(base,second,'post_work_J')
            and base['post_J_m']['value']*base['post_work_J']['value']>0):
        aux.append('work')
    for k in ('share','amp'):
        x,y = 'ctrl_'+k,'force_'+k
        if (replicated(base,second,x) and replicated(base,second,y)
                and base[x]['value']*base[y]['value']>0):
            aux.append('spectrum_'+k)
    extreme = replicated(base,second,'fall',5.)
    return dict(full_behavior=full,half_behavior=half,corroboration=aux,extreme_fall=extreme,
                qualifies=bool((full and aux) or len(half)>=2 or extreme))


def factorial(cells):
    """Common four-cell sample. Report absolute, not relative, paired contrasts."""
    result = {}
    for k in FIELDS:
        a,b,c,d = [cells[arm][k].astype(float) for arm in ARMS]
        keep = np.isfinite(np.stack([a,b,c,d])).all(0)
        if k not in BINARY:
            keep &= np.stack([cells[arm]['full'] for arm in ARMS]).all(0)
        contrasts = dict(drop=((b-a)+(d-c))*.5,average=((c-a)+(d-b))*.5,
                         interaction=(d-c)-(b-a))
        result[k] = dict(common=int(keep.sum()),**{
            name:dict(mean=float(z[keep].mean()),median=float(np.median(z[keep]))) if keep.any() else None
            for name,z in contrasts.items()})
    return result


def trajectories(row):
    parent = ev.closed(row['parent'])
    check(sha(parent/'summary.json')==row['parent_sha'],'parent drift')
    source = read(parent/'summary.json')
    path = Path(source['recordings'])/'commands.npz'
    check(sha(path)==source['metrics']['artifact_sha256'],'panel integrity')
    with np.load(path) as z:
        check(ev.verify_matrix(z,row['panel'])==row['matrix_sha'],'scenario verification')
        return {k:z[k] for k in ('pose','vel','ctrl','first','reason','restart','q0','v0')}


def prefix(x,y):
    check(all(np.array_equal(x[k],y[k]) for k in ('restart','q0','v0')),'initial states')
    stop = x['restart']>=0
    window = np.where(stop,x['restart'],600)
    realized = np.minimum(np.minimum(x['first'],y['first']),window)
    report = {}
    for group,mask in [('before_release',stop),('no_stop_controls',~stop)]:
        left,right = x['first']<window,y['first']<window
        s = dict(n=int(mask.sum()),reach_both=int((mask&(realized==window)).sum()),
                 only_left_fail=int((mask&left&~right).sum()),
                 only_right_fail=int((mask&~left&right).sum()))
        for k in ('pose','vel','ctrl'):
            gaps = [float(np.max(np.abs(x[k][:realized[i],i]-y[k][:realized[i],i])))
                    for i in np.flatnonzero(mask&(realized>0))]
            s[k] = dict(n=len(gaps),exact=gaps.count(0.),p50=float(np.median(gaps)) if gaps else None,
                        max=max(gaps,default=None))
        report[group] = s
    return report


def compare(seed):
    check(seed in SEEDS and os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'lease')
    scores,records,inputs = {},{},{}
    for arm in ARMS:
        for panel in PANELS:
            d = ev.closed(score.key(arm,seed,panel))
            r,x = extract(d)
            check((r['arm'],r['seed'],r['panel'])==(arm,seed,panel),'cell identity')
            scores[arm,panel],records[arm,panel] = x,r
            inputs[d.name] = sha(d/'summary.json')
    check(all(len({r[k] for r in records.values()})==1 for k in ('initial_sha256','schedule_sha256')),
          'unpaired initial weights or schedule')
    check(len({r['checkpoint'] for r in records.values()})==4,'checkpoint count')
    check(all(len({records[a,p]['checkpoint'] for p in PANELS})==1 for a in ARMS),'checkpoint drift')
    check(all(len({records[a,p]['matrix_sha'] for a in ARMS})==1 for p in PANELS),'panel drift')
    timing,prefixes = {},{}
    for arm in ARMS:
        left = trajectories(records[arm,'now'])
        prefixes[arm],timing[arm] = {},{}
        for panel in PANELS[1:]:
            prefixes[arm][panel] = prefix(left,trajectories(records[arm,panel]))
            timing[arm][panel] = pair(scores[arm,'now'],scores[arm,panel])
    panels = {}
    for p in PANELS:
        cells = {a:scores[a,p] for a in ARMS}
        panels[p] = dict(factorial=factorial(cells),edges={a+'__'+b:pair(cells[a],cells[b]) for a,b in EDGES},
                         counts={a:records[a,p]['stops'] for a in ARMS})
    gates = {}
    for edge,base in panels['now']['edges'].items():
        gates[edge] = {p:gate(base,panels[p]['edges'][edge]) for p in PANELS[1:]}
    signal = any(item['qualifies'] for edge in gates.values() for item in edge.values())
    out = ev.OUT/key(seed)
    out.mkdir(parents=True,exist_ok=False)
    result = dict(id=out.name,ok=True,passed=False,seed=seed,source=head(),driver=sha(Path(__file__)),
                  at=now(),inputs=inputs,updates=0,physics_steps=0,rule=RULE,panels=panels,edges=gates,
                  timing_vs_now=timing,prefix_vs_now=prefixes,behavior_separated=signal,
                  initial_sha256=records[ARMS[0],PANELS[0]]['initial_sha256'],
                  schedule_sha256=records[ARMS[0],PANELS[0]]['schedule_sha256'],
                  expand_seeds=bool(seed==7321 and signal),
                  next_seeds=list(SEEDS[1:]) if seed==7321 and signal else [],**FLAGS)
    save(out/'summary.json',result)
    print(out.name,result['expand_seeds'],gates,flush=True)


if __name__=='__main__':
    compare(int(sys.argv[1]))
