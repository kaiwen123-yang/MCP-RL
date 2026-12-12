"""One frozen DR roster. Four calibration checks before opening the remaining pairs."""
from pathlib import Path
from p02x.resident import head,ROOT,read,put,POOL,FLAGS
from p02x.ladder import sha
import fcntl,os,subprocess as sp,time,sys,collections
REV=head()
DEST=ROOT/'work/p04/domains'
J=POOL/'jobs'
ORDER=(8,9,0,4,2,10,6,3,11,7,1,5)
PILOTS=ORDER[:4]
MODULE='p04.closed_domain'
def name(i):return f'P04-dev-DR-{i:02d}'
def ensure(v,reason):
    if not v:raise ValueError(reason)
def observe(i,row,proc):
    k=name(i);f=J/(k+'.json')
    root=DEST.parent/k
    if not f.is_file():
        if row['state']=='submitted' and proc is not None and proc.poll() is None:return
        ensure(row['state']=='pending' and not (DEST.parent/(k+'.issued')).exists(),'uncertain identity')
        return
    t=read(f)
    ensure(t['runtime']==str(ROOT) and t['job']==k and t['command'][1:]==['-B','-u','-m',MODULE,str(i)]
           and (DEST.parent/(k+'.issued')).read_text().strip()==REV,'binding')
    row.update(state=t['state'],pid=t.get('pid'),started=t.get('started'))
    if (root/'status.json').exists():
        z=read(root/'status.json')
        row.update(closed=len(z.get('rows',{})),active=z.get('active'),status=z['status'])
    if t['state']!='ended':
        ensure(Path('/proc',str(t['owner_pid'])).is_dir(),'no lease owner')
        return
    ensure(not t['exit_code'],'lease exit '+str(t['exit_code']))
    r=read(root/'result.json')
    ensure(r['id']==k and r['planned']==2,'wrong denominator')
    row.update(pair_verified=r.get('pair_verified'),physical_effect_verified=r.get('physical_effect_verified'),prefix_verified=r.get('prefix_verified'))
    row.update(state='done',status=r['status'],closed=len(r['rows']),receipt=str(root/'result.json'),
               sha256=sha(root/'result.json'),lease_sha=sha(f),successes=r['successes'])
def main():
    ensure(os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0' and ROOT.name.endswith(REV[:12]),'frozen runtime only')
    DEST.mkdir(exist_ok=True)
    guard=(DEST/'lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=DEST/'status.json';f=DEST/'plan.json'
    spec=dict(source=REV,order=ORDER,pilots=PILOTS,seed=202612122225,parents=12,planned=24,
              conditions='same sampled physics at the same source state; no replacement of ineligible parents',
              plan_file=sha(Path(__file__).with_name('closed_domains.json')))
    if not f.is_file():put(f,spec)
    ensure(read(f)==dict(spec,order=list(ORDER),pilots=list(PILOTS)),'design drift')
    d=read(path) if path.exists() else dict(source=REV,plan_sha=sha(f),rows={name(i):dict(state='pending') for i in ORDER},**FLAGS)
    ensure(d['source']==REV and d['plan_sha']==sha(f),'snapshot drift')
    p={};rows=d['rows'];end={'done','reconcile','blocked'}
    while True:
        for proc in p.values():proc.poll()
        for i in ORDER:
            r=rows[name(i)]
            if r['state'] in end:continue
            try:observe(i,r,p.get(i))
            except Exception as ex:r.update(state='reconcile',reason=repr(ex))
        busy=sum(r['state'] in ('waiting','submitted','running') for r in rows.values())
        # The release file is created only after inspecting real force and material traces.
        release=DEST/'verified.json'
        approved=False
        if release.is_file():
            record=read(release)
            ensure(record['source']==REV and record['plan_sha']==d['plan_sha'] and record['physical_checks_passed'],'release mismatch')
            approved=True
        if not approved and all(rows[name(i)]['state'] in end for i in PILOTS):
            good=[i for i in PILOTS if all(rows[name(i)].get(a) for a in ('pair_verified','prefix_verified','physical_effect_verified')) and rows[name(i)]['closed']==2]
            if len(good)==len(PILOTS):
                put(release,dict(source=REV,plan_sha=d['plan_sha'],physical_checks_passed=True,pilots=good,
                          verified={name(i):rows[name(i)]['sha256'] for i in good}))
                approved=True
            else:d.update(inspect_eligibility=[i for i in PILOTS if i not in good])
        hold=(DEST/'HOLD').exists()
        for i in ORDER:
            k=name(i);r=rows[k]
            if r['state']!='pending':continue
            if (DEST/'close-pending').exists():
                r.update(state='blocked',reason='engineering check stopped expansion');continue
            if i not in PILOTS and not approved:continue
            if busy>=6 or hold:break
            ensure(not (J/(k+'.json')).exists() and not (DEST.parent/k).exists(),'occupied identity')
            r.update(state='submitted',at=time.time());put(path,d)
            args=['bash','scripts/p04/launch.sh',k,'1','5','0','6',MODULE,str(i)]
            p[i]=sp.Popen(args,env=dict(os.environ,P04_SHA=REV,CODEX_HOOK='0'),cwd=ROOT)
            print(k,p[i].pid,flush=True);busy+=1
        d.update(updated=time.time(),hold=hold,physical_checks_passed=approved,active=busy,
                closed=sum(r.get('closed',0) for r in rows.values()),done=sum(r['state']=='done' for r in rows.values()),
                issues=[k for k,r in rows.items() if r['state']=='reconcile'])
        if all(r['state'] in end for r in rows.values()):
            put(path,dict(d,finished=time.time()));break
        put(path,d)
        time.sleep(10)
if __name__=='__main__':main()
