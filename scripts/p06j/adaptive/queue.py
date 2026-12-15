"""Finite supplemental CPU queue. Reconcile already issued anchors and first random parent."""
import fcntl,os,shutil,subprocess as sp,time,hashlib
from pathlib import Path
from p02x.resident import ROOT,POOL,read,put,head,FLAGS
from p04.native_review import sha,check
from .design import encoded
from .supplement import INDEX as ORDER,name,spec,encoded as expanded

REV=head()
LEAD='50cabffeebd26dcd077a32457c4f87864fd1e148'
PIN='8a6c191eb4339c70fe831c4e80afbccc27d492ea8b7f22c84bcdb6150bd504e5'
JOBS=POOL/'jobs'
OUT=ROOT/'work/p04'
DEST=OUT/'j6-adaptive'
WIDTH=3
MODULE='p06j.adaptive.run'
FIRST=(5,49,92)

def inspect(i,row,child):
    k=name(i);ticket=JOBS/(k+'.json')
    if not ticket.is_file():
        if row['state']=='submitted' and child and child.poll() is None:return
        check(i not in FIRST and row['state']=='pending' and not (OUT/(k+'.issued')).exists(),'lost issuance')
        return
    t=read(ticket)
    rev=LEAD if i in FIRST else REV
    folder=ROOT.parent/('MCP-RL-p04-'+rev[:12])/'work/p04'/k
    check(t['job']==k and t['runtime']==str(folder.parents[2]) and t['command'][1:]==['-B','-u','-m',MODULE,str(i)]
          and (folder.parent/(k+'.issued')).read_text().strip()==rev,'lease identity')
    check(t['demand']['gpu_mib']==0 and t['demand']['cores']==1,'resource binding')
    row.update(state=t['state'],source=rev,pid=t.get('pid'),started=t.get('started'))
    if (folder/'status.json').is_file():
        s=read(folder/'status.json')
        row.update(stage=s.get('status'),active=s.get('active'),closed=len(s.get('rows',{})),passes=s.get('successes',0))
        check(s['planned']==row['planned'] and s['id']==k,'denominator')
    if t['state']!='ended':
        check(Path('/proc',str(t['owner_pid'])).is_dir(),'missing lease owner')
        return
    check(t['exit_code']==0,'unexpected process status')
    result=folder/'result.json'
    s=read(result)
    check(s['id']==k and s['source']==rev and len(s['rows'])+s['unissued']==row['planned'],'final attribution')
    row.update(state='done',lease=sha(ticket),receipt=sha(result),unissued=s['unissued'],active=None,ended=t['ended'])
    check(s['blocked'] is False,'investigate '+s['status'])
    if s['status']=='complete':
        check(sha(folder/'measures.json')==s['measurements'],'summary drift')
        m=read(folder/'measures.json')
        check(len(m['paired'])==row['planned']-(0 if i in (5,49,105,149) else 2) and len(m['observed'])==row['planned'],'pair ledger')
        row.update(treated=sum(bool(z['edits']['verified']) for z in m['observed'].values()),
                   paired=sum(z['common_valid'] for z in m['paired'].values()))
def main():
    check(os.environ.get('TMUX') and os.environ.get('CODEX_HOOK')=='0' and ROOT.name.endswith(REV[:12]),'frozen tmux')
    lock=(POOL/'p06j-adaptive.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    DEST.mkdir(exist_ok=True)
    check(hashlib.sha256(encoded()).hexdigest()==PIN,'sealed plan')
    check(hashlib.sha256(expanded()).hexdigest()=='9c601d5e436d30f46ade1fcc6fd34953d66781d0e6d187730dcf9dc5db97caf1','amendment')
    for script in ['adaptive/design.py','control.py','reader.py']:
        check(sha(ROOT/'scripts/p06j'/script)==sha(ROOT.parent/('MCP-RL-p04-'+LEAD[:12])/'scripts/p06j'/script),'source drift')
    plan=dict(source=REV,lead=LEAD,roster=PIN,registered=184,new=172,archived=12,order=ORDER,width=WIDTH,resources=[1,4,0,5],**FLAGS)
    reg=DEST/'plan.json';state=DEST/'status.json'
    if not reg.is_file():put(reg,plan)
    check(read(reg)==plan,'plan identity')
    rows={name(i):dict(state='pending',planned=spec(i)['planned']) for i in ORDER}
    d=read(state) if state.is_file() else dict(source=REV,plan_sha=sha(reg),rows=rows,**FLAGS)
    check(d['plan_sha']==sha(reg) and set(d['rows'])==set(rows),'prior state')
    rows=d['rows'];children={}
    while True:
        for p in children.values():p.poll()
        for i in ORDER:
            k=name(i);r=rows[k]
            if r['state'] in ('done','reconcile'):continue
            try:inspect(i,r,children.get(i))
            except Exception as exc:r.update(state='reconcile',reason=repr(exc))
        busy=sum(r['state'] in ('submitted','waiting','running') for r in rows.values())
        old_busy=sum(read(f)['state']!='ended' for pattern in ('P04-dev-J6-*.json','P04-dev-J6I-*.json') for f in JOBS.glob(pattern))
        issues=[k for k,v in rows.items() if v['state']=='reconcile']
        free=shutil.disk_usage(DEST).free/2**30
        held=(DEST/'HOLD').exists() or free<90
        if not held and not issues:
            for i in ORDER:
                if busy>=WIDTH or old_busy+busy>=8:break
                k=name(i);row=rows[k]
                if row['state']!='pending':continue
                check(i not in FIRST and not (JOBS/(k+'.json')).exists() and not
                   list(ROOT.parent.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')) and not (OUT/k).exists(),'duplicate identity')
                args=['bash','scripts/p04/launch.sh',k,'1','4','0','5',MODULE,str(i)]
                row.update(state='submitted',at=time.time());put(state,d)
                children[i]=sp.Popen(args,cwd=ROOT,env=dict(os.environ,CODEX_HOOK='0',P04_SHA=REV,CUDA_VISIBLE_DEVICES=''))
                busy+=1;print(k,children[i].pid,flush=True)
        d.update(active=busy,held=held,issues=issues,free_gib=round(free,1),other_native=old_busy,
                 closed=sum(r.get('closed',0) for r in rows.values()),done=sum(r['state']=='done' for r in rows.values()),updated=time.time())
        if busy==0 and (issues or d['done']==len(rows)):
            put(state,dict(d,finished=time.time(),outcome='inspect' if issues else 'complete'));return
        put(state,d);time.sleep(12)
if __name__=='__main__':main()
