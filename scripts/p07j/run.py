"""Execute one sealed J7 parent and all assigned COW branches in one W61 lease."""
import json
import os
import sys
import traceback
from p02x.resident import ROOT, POOL, put, read, head, FLAGS
from p04.native_review import sha, check
from .design import spec, key, digest


def main(line,i):
    check(os.environ.get('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0' and
          os.getenv('CUDA_VISIBLE_DEVICES')=='', 'CPU W61 required')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    rev = head()
    job = key(line,i)
    out = ROOT/'work/p04'/job
    check(ROOT.name=='MCP-RL-p04-'+rev[:12] and (out.parent/(job+'.issued')).read_text().strip()==rev,
          'frozen assignment')
    cfg = spec(line,i)
    out.mkdir(exist_ok=False)
    put(out/'assignment.json',cfg)
    measures = dict(rows={}, pairs={}, errors={})
    try:
        from p04 import xdr_world as x
        x.load_modules()
        x.torch.set_num_threads(1)
        check(not x.torch.cuda.is_available(), 'GPU visibility')
        from p04.closed_audit import native
        from p06j.strict import REJECT
        from .measure import score, pair
        from .grid import Grid, configure
        control = Grid
        if line == 'feedback':
            from .feedback import Feedback, configure
            control = Feedback
        def plain(v):
            return json.loads(json.dumps(v, default=native, allow_nan=False))
        def verify(status,folder,arm,card,row):
            label = card+'-'+arm
            path = folder/label
            if row.get('stop') and row['stop'] not in x.KNOWN|{REJECT}:
                return 'unknown_stop'
            if row.get('hold_violation') or row.get('unbound_lift_ticks'):
                return 'authorization_error'
            if row['completed'] and not (row['hard_verified'] and row['port_verified']):
                return 'command_error'
            if card=='hidden_hold' and 'short_brake-'+arm in status['rows']:
                common = x.same_estimator(folder,arm)
                status['checks'][arm] = common
                if common['matched'] is False:
                    return 'early_release_leak'
            if arm!=cfg['arms'][0]:
                ref = folder/(card+'-'+cfg['arms'][0])
                proof = pair(ref,path,read(ref/'result.json'),row,arm=='twin')
                measures['pairs'][label] = plain(proof)
            try:
                measures['rows'][label] = plain(score(path,row))
            except Exception:
                # Preserve raw physics for independent rescoring. Do not change the denominator.
                measures['errors'][label] = traceback.format_exc()
            put(folder/'measures.json',measures)
        d = x.p.execute(cfg,out,control=control,setup=x.dr.build,select=x.select,
                        configure=configure,verify=verify)
        no_entry = d['status'] in ('no_source','no_decision') and d.get('reason') in x.KNOWN|{'no registered entry'}
        d['blocked'] = not (no_entry or (d['status']=='complete' and len(d['rows'])==cfg['planned']))
        d = plain(d)
    except Exception:
        error = traceback.format_exc()
        print(error,flush=True)
        d = read(out/'status.json') if (out/'status.json').exists() else dict(id=job,planned=cfg['planned'],rows={})
        d.update(status='technical_error', blocked=True, error=error)
    d.update(source=rev,manifest=digest(line),unissued=cfg['planned']-len(d['rows']),cpu=sorted(os.sched_getaffinity(0)),
             gpu=0,score_errors=list(measures['errors']), **FLAGS)
    if (out/'measures.json').is_file():
        d.update(measures_sha=sha(out/'measures.json'))
    put(out/'status.json',d)
    put(out/'result.json',d)
    print(job,d['status'],d['blocked'],len(d['rows']),flush=True)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
