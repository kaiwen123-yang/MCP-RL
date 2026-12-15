"""P08 standalone progress and final, bounded W61 report. No experiment relaunch."""
from p08.queue import ROOT,BASE,J,POOL,PUB,W,read,put,check,now,sha
from pathlib import Path
from collections import Counter
import json,os,sys,time,subprocess as sp,fcntl,shutil,datetime,traceback
PIN=ROOT/'experiments/terrain_memory/p08/runtime.json'
REG=read(PIN)
D=W/'P08-final'
END='P04-dev-P8-closed-report'
def home(line):return BASE/('MCP-RL-p04-'+REG[line]['source'][:12])/'work/p04'
def collect():
    records={};seen=set();active={};done=Counter()
    for k,info in REG.items():
        root=home(k);q=root/('P08-'+k);state=read(q/'status.json')
        check(sha(q/'plan.json')==state['registry']==info['registry'] and state['source']==info['source']
              and len(state['tasks'])==info['jobs'] and not seen.intersection(state['tasks']),'source mismatch '+k)
        seen.update(state['tasks'])
        records[k]={key:state.get(key)for key in ('at','counts','delivered','physical','held','issues','finished','outcome','phase')}
        done.update(state.get('counts',{}))
        for job,row in state['tasks'].items():
            if row['stage']!='running':continue
            r={}
            for fn in ('live.json','status.json'):
                p=root/job/fn
                if p.exists():
                    s=read(p)
                    r.update({z:s[z] for z in ('at','update','optimizer_steps','step','phase','active','decisions_s','reserved','samples_s')if z in s})
                    if 'rows'in s:r['branches']=len(s['rows'])
            active[job]=r
    check(len(seen)==575,'plan count')
    gpu=sp.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],text=True).strip()
    return dict(at=now(),cpu=read(BASE/'P08-cpu-20261215/latest.json'),gpu_pct_used_total_mib_watts=gpu,
        disk_free_gib=round(shutil.disk_usage(W).free/2**30,2),registered=len(seen),counts=done,queues=records,active=active,
        delivered=sum(r['delivered']or 0 for r in records.values()),settled=all(r['finished']for r in records.values()))
def stage_report(out):
    from p08 import candidate_summary,rigid_summary,timing_summary,contrast_summary
    errors={}
    for k,fn in (('timing',timing_summary.report),('candidate',candidate_summary.collect),
                 ('rigid',rigid_summary.report),('contrast',contrast_summary.report)):
        try:
            r=fn(home(k));put(out/(k+'.json'),r)
            if r.get('errors') or r.get('issues'):errors[k]='see report'
        except Exception:
            errors[k]=traceback.format_exc()
    return errors
def report():
    check(os.environ.get('W61_SLOTS') and (W/(END+'.issued')).read_text().strip()==os.environ['P04_SHA'],'lease')
    out=W/END;out.mkdir()
    live=collect();check(live['settled'],'not settled')
    issues=stage_report(out)
    receipts={};training={};clock={};assets=[];seen=set()
    for line in REG:
        src=home(line);q=src/('P08-'+line)
        s=read(q/'status.json')
        put(out/(line+'-state.json'),s)
        plan=read(q/'plan.json')
        for job,t in s['tasks'].items():
            if t['stage']!='done':
                issues[job]=t;continue
            f=src/job/'result.json';j=J/(job+'.json')
            check(sha(f)==t['result'] and sha(j)==t['lease'],'digest '+job)
            r=read(f);ticket=read(j);receipt=read(PUB/'complete'/j.name)
            check(r['id']==job==receipt['job'] and r['source']==receipt['source']==s['source']
                  and receipt['ticket_sha256']==t['lease'] and [a['id']for a in receipt['assets']]==t['assets'],'identity')
            for a in receipt['assets']:
                check(a['state']=='uploaded' and a['id']not in seen and a==read(PUB/'proofs'/(a['name']+'.json')),'asset')
                assets.append(a);seen.add(a['id'])
            receipts[job]=dict(line=line,stage=t['status'],physical=t['physical'],planned=r['positions'],
                code=r['source'],sha=t['result'],assets=t['assets'])
            if line in ('learn','forecast','recover','contrast','gpu'):
                training[job]={k:r[k] for k in ('arm','actual_arm','seed','panel','optimizer_steps','stops','test','status','actor_hash','weight_digest','initial_sha256','schedule_sha256','checkpoint','physical','peak_reserved_mib')if k in r}
            if line in ('bench','gpu'):
                row=plan['rows'][job]
                clock[job]=dict(width=row['width'],line=line,registered=ticket['registered'],started=ticket['started'],
                    ended=ticket['ended'],signature=t['signature'],physical=t['physical'],bytes=t['bytes'],
                    delivered=max(a['at']for a in receipt['assets']))
    put(out/'training.json',training);put(out/'clocks.json',clock)
    put(out/'receipts.json',receipts);put(out/'assets.json',assets);put(out/'issues.json',issues)
    put(out/'runtime.json',REG)
    put(out/'result.json',dict(id=END,source=os.environ['P04_SHA'],status='inspect' if issues else 'complete',
        technical_issues=len(issues),completed=len(receipts),assets=len(assets),at=now(),snapshot=live))
def watch():
    check(os.getenv('TMUX') and ROOT.name=='MCP-RL-p04-'+os.environ['P04_SHA'][:12],'manager')
    D.mkdir(exist_ok=True)
    lock=(POOL/'p08-final.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        r=collect();put(D/'latest.json',r)
        with (D/'history.jsonl').open('a')as f:f.write(json.dumps(r)+'\n')
        if r['queues']['bench']['outcome']=='complete' and not (D/'retire.status').exists():
            # Each 4-width parent is already digested. Raw control packets are not inputs to the reader.
            from p08.retire import main
            try:main('bench');put(D/'retire.status',dict(at=now(),action='see P08-clean-20261215/bench.json'))
            except Exception:put(D/'retire.status',dict(error=traceback.format_exc()))
        if r['settled']:break
        time.sleep(120)
    ticket=J/(END+'.json')
    if not ticket.exists():
        check(not (W/(END+'.issued')).exists() and not (W/END).exists(),'ambiguous report issue')
        sp.run(['bash','scripts/p04/launch.sh',END,'1','3','0','1','p08.finish','report'],
            check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    while True:
        lease=read(ticket)
        if lease['state']=='ended':
            check(lease['exit_code']==0,'report error')
            receipt=PUB/'complete'/ticket.name
            if receipt.exists():
                p=read(receipt);check(p['ticket_sha256']==sha(ticket),'final receipt')
                put(D/'complete.json',p);return
        time.sleep(30)
if __name__=='__main__':
    check(os.getenv('CODEX_HOOK')=='0','hook')
    {'watch':watch,'report':report,'snapshot':lambda:print(json.dumps(collect()))}[sys.argv[1]]()
