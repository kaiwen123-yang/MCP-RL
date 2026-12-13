"""One independent W61 CPU parent with matched branch-level COW and exact command checks."""
import sys,os,json,traceback
from p02x.resident import ROOT,POOL,put,read,head
from p04.native_review import check,sha
from .design import ANCHORS,CARDS,METHODS,FIXED
from .supplement import name,spec,INDEX as ORDER

def main(i):
    check(i in ORDER and os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0','W61 only')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    rev=head();job=name(i);out=ROOT/'work/p04'/job
    check(ROOT.name=='MCP-RL-p04-'+rev[:12] and (out.parent/(job+'.issued')).read_text().strip()==rev,'frozen job')
    cfg=spec(i);i=cfg['parent'];out.mkdir(exist_ok=False)
    evidence={};rows={};paired={};prior={}
    try:
        from p04 import xdr_world as x
        x.load_modules();x.torch.set_num_threads(1)
        from p04.closed_audit import native
        from p06j.strict import REJECT
        from p06j.impact.landing import base_path
        from .controller import Adaptive,configure
        from p06j.audit import readback
        from .measure import profile,contrast,confirm
        def normalized(v):return json.loads(json.dumps(v,default=native,allow_nan=False))
        put(out/'assignment.json',cfg)
        if i in ANCHORS:
            for card in CARDS:
                source=base_path(cfg,out,card)
                check((source/'result.json').is_file(),'anchor not ready')
                prior[card]=profile(source)
                other=FIXED/f'P04-dev-J6I-r1-{i:02d}'/(card+'-combined')
                check(read(other.parent/'parent.json')['stamp']==read(source.parent/'parent.json')['stamp'],'anchor state')
                prior[card+'-fixed']=profile(other)
                blind=other.parent/(card+'-blind')
                prior[card+'-early_fixed']=profile(blind)
        def verify(status,folder,arm,card,row):
            if row.get('stop') and row['stop'] not in (x.KNOWN|{REJECT}):return 'unknown_stop'
            if row.get('hold_violation') or row.get('unbound_lift_ticks'):return 'permission_mismatch'
            if row['completed'] and not (row['hard_verified'] and row['port_verified']):return 'command_error'
            label=card+'-'+arm;path=folder/label
            obs=profile(path)
            evidence[label]=readback(path)
            evidence[label]['adaptive']=confirm(path)
            rows[label]=obs
            if arm=='base':prior[card]=obs
            else:paired[label]=contrast(base_path(cfg,out,card),path,prior[card],obs)
            if all(c+'-'+arm in status['rows'] for c in CARDS):
                prev=x.same_estimator(folder,arm)
                status['checks'][arm]=prev
                if prev['matched'] is False:return 'release_leak'
            put(out/'measures.json',normalized(dict(controls=prior,paired=paired,observed=rows,readback=evidence)))
        d=x.p.execute(cfg,out,control=Adaptive,setup=x.dr.build,select=x.select,configure=configure,verify=verify)
        d.update(blocked=not (d['status']=='complete' or (d['status'] in ('no_decision','no_source') and
            d.get('reason') in x.KNOWN|{'no registered entry'} and i not in ANCHORS)))
        if d['status']=='complete':
            check(len(d['rows'])==len(rows)==cfg['planned'],'incomplete receipt')
            check(len(paired)==cfg['planned']-(0 if i in ANCHORS else 2),'matched cards')
        d=normalized(d)
    except Exception:
        error=traceback.format_exc()
        d=read(out/'status.json') if (out/'status.json').is_file() else dict(id=job,planned=cfg['planned'],rows={},spec=cfg)
        d.update(blocked=True,status='technical_error',error=error)
        print(error,flush=True)
    d.update(source=rev,unissued=cfg['planned']-len(d['rows']),cpu=sorted(os.sched_getaffinity(0)),
        measurements=sha(out/'measures.json') if (out/'measures.json').exists() else None)
    put(out/'status.json',d);put(out/'result.json',d)
    print(job,d['status'],d['blocked'],len(d['rows']),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
