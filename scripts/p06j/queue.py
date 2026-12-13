"""Frozen J6 execution owner. Inspect a real matched pair before opening two CPU lanes."""
from pathlib import Path
import os,fcntl,shutil,time,json,subprocess as sp,hashlib
from p02x.resident import ROOT,POOL,read,put,head,FLAGS
from p04.native_review import check,sha
from .plan import key,ORDER,spec,encoded
from .continuation import OLD_ROOT,SEAL,assignment

HERE=ROOT/'work/p04';STATE=HERE/'j6-rest';JOBS=POOL/'jobs';REV=head()
WIDTH=2
PIN='a51fc218c4a9953dab7d91273b857bf7c7a45ecff217d526761b6272eb980604'
LIVE='40688d9ac5af80e5881cd68fed28dfcbc5003140'
def verify_pilot():
    name=key('live',72);ticket=JOBS/(name+'.json')
    t=read(ticket);base=Path(t['runtime'])
    if t['state']!='ended':
        check(Path('/proc',str(t['owner_pid'])).is_dir(),'lost pilot owner')
        return None
    check(t['job']==name and t['exit_code']==0 and base.name=='MCP-RL-p04-'+LIVE[:12],'pilot binding')
    receipt=base/'work/p04'/name/'result.json';v=read(receipt)
    check(v.get('source')==LIVE and v.get('pilot_verified') and not v['blocked'],'no verified matched pilot')
    trial=v['rows']['short_brake-lf']
    a=v['paired']['short_brake-pd9-lf'];fields=a['differences']
    check(a['joint_command_changed'] and a['ground_response_changed'] and fields['applied_ctrl']['first_ms']<=fields['raw_fz']['first_ms']
          and trial['transfer']['nonzero_applied'] and trial['policy_force_verified'] and
          trial['clock_audit']['rebuilt_frames']==2250 and trial['hard_verified'] and trial['port_verified'],'pilot consumption')
    return dict(job=name,lease=sha(ticket),receipt=sha(receipt),command_ms=fields['applied_ctrl']['first_ms'],
                grf_ms=fields['raw_fz']['first_ms'],forward=trial['online']['forward'])
def observe(i,r,proc):
    k=key('rest',i);f=JOBS/(k+'.json');folder=HERE/k
    if not f.is_file():
        if r['state']=='submitted' and proc and proc.poll() is None:return
        check(r['state']=='pending' and not (HERE/(k+'.issued')).exists(),'lost launch')
        return
    t=read(f)
    check(t['runtime']==str(ROOT) and t['job']==k and (HERE/(k+'.issued')).read_text().strip()==REV and
          t['command'][1:]==['-B','-u','-m','p06j.run','rest',str(i)],'task identity')
    r.update(state=t['state'],started=t.get('started'),pid=t.get('pid'))
    if (folder/'status.json').exists():
        z=read(folder/'status.json')
        r.update(status=z['status'],active=z.get('active'),recorded=len(z['rows']),
                 executed=sum(bool(v.get('steps')) for v in z['rows'].values()),successes=z.get('successes',0))
    if t['state']!='ended':
        check(Path('/proc',str(t['owner_pid'])).exists(),'missing W61 owner')
        return
    check(t['exit_code']==0,'worker exit '+str(t['exit_code']))
    receipt=folder/'result.json';d=read(receipt)
    check(d['id']==k and d['source']==REV and d['planned']==len(d['rows'])+d['unissued']==r['planned'],'denominator')
    r.update(lease_sha=sha(f),receipt_sha=sha(receipt),state='done',unissued=d['unissued'],ended=t['ended'],
        active=None,verified=sum(v.get('full',False) for v in d.get('readback',{}).values()),
        stops={a:b.get('stop') for a,b in d['rows'].items() if not b.get('success')})
    check(d['blocked'] is False,'engineering refusal: '+d['status'])
def main():
    check(os.getenv('TMUX') and os.environ.get('CODEX_HOOK')=='0' and ROOT.name=='MCP-RL-p04-'+REV[:12],'run in frozen tmux')
    STATE.mkdir(exist_ok=True)
    lock=(POOL/'p06j-rest.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check(hashlib.sha256(encoded()).hexdigest()==PIN,'assignment changed')
    path=STATE/'status.json';reg=STATE/'plan.json'
    original_state=OLD_ROOT/'work/p04/j6-panel/status.json'
    old=read(original_state)
    check(key('panel',49) in old['issues'] and old['rows'][key('panel',49)]['receipt_sha']==SEAL,'missing isolated original')
    order=[49]+list(range(72,80))
    plan=dict(source=REV,order=order,registered=160,new_total=152,prior=8,calibration=2,
              pending_branch_budget=136,legacy_05=12,legacy_49=2,lanes=WIDTH,roster=PIN,resources=[1,5,0,6],**FLAGS)
    if not reg.is_file():put(reg,plan)
    check(read(reg)==plan,'plan drift')
    rows={key('rest',i):dict(state='pending',planned=assignment(i)['planned']) for i in order}
    d=read(path) if path.is_file() else dict(source=REV,plan_sha=sha(reg),rows=rows,**FLAGS)
    check(d['plan_sha']==sha(reg) and d['source']==REV and set(d['rows']) in (set(rows),set(rows)|{key('rest',5)}),'snapshot drift')
    rows=d['rows'];children={}
    while True:
        for p in children.values():p.poll()
        if not d.get('pilot'):
            try:d['pilot']=verify_pilot()
            except Exception as exc:d['pilot_issue']=repr(exc)
        for i in order:
            k=key('rest',i);r=rows[k]
            if r['state'] in ('done','reconcile'):continue
            try:observe(i,r,children.get(i))
            except Exception as exc:r.update(state='reconcile',reason=repr(exc))
        issues=[k for k,r in rows.items() if r['state']=='reconcile']
        old=read(original_state)
        check(key('panel',49) in old['issues'],'predecessor quarantine changed')
        external=[read(f) for f in JOBS.glob('P04-dev-J6-*.json') if f.stem not in rows and read(f)['state']!='ended']
        check(all(t['job']==key('panel',5) for t in external),'foreign J6 writer')
        if not external:
            prev=read(OLD_ROOT/'work/p04'/key('panel',5)/'result.json')
            if prev.get('blocked'):
                d['legacy_05_issue']=prev['status']
                if prev['status']=='command_failure' and prev['unissued'] and key('rest',5) not in rows:
                    extra=assignment(5)
                    rows[key('rest',5)]=dict(state='pending',planned=extra['planned'])
                    d['inherited_05_suffix']=extra['planned']
        if key('rest',5) in rows and 5 not in order:order.insert(0,5)
        if d.get('pilot_issue'):issues.append('pilot')
        busy=sum(r['state'] in ('submitted','waiting','running') for r in rows.values())
        free=shutil.disk_usage(STATE).free/2**30
        held=(STATE/'HOLD').exists() or free<90
        if not held and not issues and d.get('pilot'):
            for i in order:
                if busy+len(external)>=WIDTH:break
                k=key('rest',i);r=rows[k]
                if r['state']!='pending':continue
                check(assignment(i)['planned']==r['planned'],'changed allocation')
                check(not (JOBS/(k+'.json')).exists() and not (HERE/k).exists() and not
                      list(ROOT.parent.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'occupied identity')
                cmd=['bash','scripts/p04/launch.sh',k,*map(str,plan['resources']),'p06j.run','rest',str(i)]
                r.update(state='submitted',submitted=time.time());put(path,d)
                children[i]=sp.Popen(cmd,cwd=ROOT,env=dict(os.environ,P04_SHA=REV,CODEX_HOOK='0',CUDA_VISIBLE_DEVICES=''))
                print(k,children[i].pid,flush=True);busy+=1
        d.update(updated=time.time(),legacy_active=[t['job'] for t in external],held=held,active=busy,free_gib=round(free,2),issues=issues,
            done=sum(t['state']=='done' for t in rows.values()),executed=sum(t.get('executed',0) for t in rows.values()))
        if not busy and (issues or (not external and d['done']==len(order))):
            put(path,dict(d,finished=time.time(),outcome='inspect' if issues else 'complete'))
            return
        put(path,d);time.sleep(10)
if __name__=='__main__':main()
