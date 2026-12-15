"""Complete missing P07 full-tuning controls under new P08 identities."""
from p07.common import ROOT,W,revision,read,put,check,sha,complete,now,PREFIX
import os,sys,traceback
from pathlib import Path

def main(job,kind,arm,seed):
    rev=revision();out=W/job
    check(os.environ.get('W61_SLOTS') and os.environ['CODEX_HOOK']=='0' and ROOT.name=='MCP-RL-p04-'+rev[:12]
          and (W/(job+'.issued')).read_text().strip()==rev,'lease')
    check(job==f'P04-dev-P8-{kind}-{arm}-{seed}' and seed in (7661,7662,7663),'identity')
    out.mkdir(exist_ok=False)
    try:
        from p07 import wide,rank
        check((kind=='wide' and arm in wide.EXTRA and (seed!=7661 or arm=='actionmix')) or
            (kind=='rank' and arm in rank.ARMS and (seed!=7661 or arm=='order')),'no duplicate')
        ref=PREFIX+(f'wide-mixed-{seed}' if kind=='wide' else f'rank-{arm}-{seed}')
        _,proof=complete(ref)
        check(proof['roundtrip'] and proof['optimizer_steps']==2048,'reference')
        put(out/'registry.json',dict(job=job,source=rev,arm=arm,seed=seed,kind=kind,reference=ref,
            prior=proof['checkpoint'],wrapper=sha(Path(__file__)),original_loader=list(wide.ARMS)))
        if kind=='wide':
            # Widen ONLY the reader whitelist in this process. Both training and
            # reload use wide.switches. The persisted P07 module stays byte-identical.
            wide.ARMS=wide.ARMS+wide.EXTRA
            r=wide.runfit(out,rev,arm,seed)
            check(r['config']['switches']==[arm=='rolemix',arm=='actionmix'],'switches')
        else:
            r=rank.runfit(out,rev,arm,seed,condition='clean')
            check(r['config']['condition']=='clean','recorded packets only')
        check(r['config']['reference']==proof['checkpoint'] and r['optimizer_steps']==2048 and
            r['roundtrip'] and sha(out/'weights.pt')==r['checkpoint'],'final identity')
        r.update(status='complete',blocked=False,reference_job=ref)
    except Exception:
        err=traceback.format_exc();print(err,flush=True)
        r=dict(blocked=True,status='technical_error',error=err)
    put(out/'result.json',dict(r,id=job,source=rev,physical=0,positions=0,finished=now()))
if __name__=='__main__':main(*sys.argv[1:4],int(sys.argv[4]))
