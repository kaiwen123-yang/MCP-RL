"""Native P08 COW worker. Two stop cards, six candidates and independent twins."""
import json
import os
import sys
import traceback
import numpy as np

from p02x.resident import ROOT, head, put, read, FLAGS
from p04.native_review import check, sha, packet
from .candidate_math import MENU, ORDER, RULES, first_event, compare_clock


def config(job,i):
    from .native import design
    check(900<=i<948 and job==f'P04-dev-P8-c-{i}', 'candidate job')
    cfg = design(i,{})
    cards = cfg['cards']
    check(cards=={'short_brake':250,'hidden_hold':750} and cfg['after_ticks']==2000
          and cfg['policy_seed']==6201 and cfg['method']=='pd9', 'native contract')
    cfg.update(job=job,group='P8C',protocol='P04-dev-P8-c',arms=ORDER,
               batches=[(arm,list(cards)) for arm in ORDER],planned=len(ORDER)*len(cards),
               action='Unmodified B0 PPO 6201, selected WBC and MPC soft objectives only.',
               autonomy='PD9 with J6 later transfer and original pre-write, gate, force and torque constraints.',
               interventions=RULES,positions=2*len(MENU),replications=2)
    return cfg


def plan_difference(left,right,release):
    rows = []
    for folder in (left,right):
        times,f = packet(folder/'w55-f','w62-horizons-*.npz',['time','planned_force'])
        rows.append((np.rint(times*500).astype(int),f))
    (a,x),(b,y) = rows
    ticks,i,j = np.intersect1d(a,b,return_indices=True)
    ret = dict(common=len(ticks),same_replan_clock=np.array_equal(a,b),first_ms=None,max_N=None)
    if not len(ticks):
        return ret
    diff = np.abs(x[i]-y[j]).reshape(len(ticks),-1).max(1)
    changes = np.flatnonzero(diff>1.e-9)
    ret['max_N'] = float(diff.max())
    if len(changes):
        ret['first_ms'] = 2*(int(ticks[changes[0]])-release)
        check(ret['first_ms']>=0,'plan changed before release')
    return ret


def analyze(path,row):
    from p07j.measure import score
    from .native import signals
    m = score(path,row)
    a,b = row['window']
    with np.load(path/'signals.npz') as z:
        m['first_event'] = first_event(m.get('handover',[]),z['raw_fz'][10*(b-a):])
    m.update(signal=signals(path),candidate=row['candidate'])
    return m


def run(job,i):
    rev = head()
    check(job==f'P04-dev-P8-c-{i}' and 900<=i<948, 'job index')
    out = ROOT/'work/p04'/job
    check(os.environ.get('W61_SLOTS') and os.getenv('CUDA_VISIBLE_DEVICES')==''
          and os.getenv('CODEX_HOOK')=='0' and ROOT.name=='MCP-RL-p04-'+rev[:12]
          and (out.parent/(job+'.issued')).read_text().strip()==rev, 'frozen CPU-only W61 lease')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    out.mkdir(exist_ok=False)
    panel = dict(rows={},pairs={},errors={})
    rows = panel['rows']
    try:
        from p04 import xdr_world as x
        x.load_modules()
        x.torch.set_num_threads(1)
        check(not x.torch.cuda.is_available(),'GPU visibility')
        from p04.closed_audit import native
        from p06j.strict import REJECT
        from p07j.measure import pair
        from .candidate_control import Candidate,configure
        cfg = config(job,i)
        put(out/'assignment.json',cfg)

        def plain(v):
            return json.loads(json.dumps(v,default=native,allow_nan=False))

        def verify(status,folder,arm,card,row):
            key = card+'-'+arm
            path = folder/key
            if row['stop'] and row['stop'] not in x.KNOWN|{REJECT}:
                return 'unknown_stop'
            if row.get('hold_violation') or row.get('unbound_lift_ticks'):
                return 'authorization_error'
            if row['completed'] and not (row['hard_verified'] and row['port_verified']):
                return 'command_error'
            if card=='hidden_hold':
                common = x.same_estimator(folder,arm)
                status['checks'][arm] = common
                if common['matched'] is False:
                    return 'early_release_leak'
            # If an optional score fails, retain its raw sibling and still
            # evaluate every registered position. No subsequent phase is
            # released until those score errors have been resolved.
            try:
                rows[key] = plain(analyze(path,row))
            except Exception:
                panel['errors'][key] = traceback.format_exc()
                print(panel['errors'][key],flush=True)
            if arm!='base':
                ref = card+'-base'
                left = folder/ref
                baseline = read(left/'result.json')
                proof = pair(left,path,baseline,row,arm=='twin')
                proof['planned_force'] = plan_difference(left,path,row['window'][1])
                if ref in rows and key in rows:
                    if arm=='twin':
                        check(rows[ref]['signal']==rows[key]['signal'] and
                              rows[ref]['candidate']==rows[key]['candidate'], 'twin telemetry mismatch')
                    proof['contrast'] = compare_clock(rows[ref],rows[key],proof,cfg['cards'][card])
                panel['pairs'][key] = plain(proof)
            put(folder/'panel.json',panel)

        d = x.p.execute(cfg,out,control=Candidate,setup=x.dr.build,select=x.select,
                        configure=configure,verify=verify)
        no_entry = d['status'] in ('no_source','no_decision') and d.get('reason') in x.KNOWN|{'no registered entry'}
        complete = d['status']=='complete' and len(d['rows'])==cfg['planned']
        d['blocked'] = not (no_entry or (complete and not panel['errors']))
        if complete and panel['errors']:
            d['status'] = 'scoring_error'
        d = plain(d)
    except Exception:
        err = traceback.format_exc()
        print(err,flush=True)
        d = read(out/'status.json') if (out/'status.json').exists() else dict(rows={})
        d.update(status='technical_error',blocked=True,error=err)
    # Count executed branches with validated result records, including physical failures.
    # A raw-only interrupted child remains visible separately.
    names = [card+'-'+arm for arm in ORDER for card in ('short_brake','hidden_hold')]
    actual = [k for k in names if (out/k/'result.json').is_file()]
    twins = sum(k.endswith('-twin') for k in actual)
    n = len(actual)-twins
    d.update(id=job,source=rev,positions=12,physical=n,unissued=12-n,
             twins=twins,twins_planned=2,physical_total=len(actual),gpu=0,
             attempted=[k for k in names if (out/k).is_dir()],
             score_errors=list(panel['errors']),cpu=sorted(os.sched_getaffinity(0)),
             scientific_pass=sum(bool(read(out/k/'result.json').get('success')) for k in actual
                                 if not k.endswith('-twin')),
             panel=sha(out/'panel.json') if (out/'panel.json').is_file() else None,**FLAGS)
    if 'successes' in d:
        d['successes_with_twins'] = d.pop('successes')
    put(out/'status.json',d)
    put(out/'result.json',d)
    print(job,d['status'],n,twins,d['blocked'],flush=True)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
