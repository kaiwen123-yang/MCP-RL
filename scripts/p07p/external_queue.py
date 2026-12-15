"""No job deadline. Clock affects only optional, whole unissued blocks of 16 parents."""
import os,time,json,shutil,subprocess as sp,fcntl,datetime,traceback
from pathlib import Path
from p02x.resident import ROOT,head,read,put,FLAGS
from .external_plan import ORIGIN,TRAIN,INDEX,key,factors,prior,sha,chk,J,ARMS
REV=head()
HERE=ROOT/'work/p04'
D=HERE/'P7X-queue'
PUBLISH=ROOT.parent/'P04-release-20261212-d57'
LIVE=('submitted','waiting','running')
TARGET=datetime.datetime.fromisoformat('2026-12-15T16:00:00+08:00').timestamp()
WIDTH=3
def snapshot_space():
    free=shutil.disk_usage(HERE).free/2**30
    ready=0;waiting=0;releasing=0
    for f in J.glob('P04-dev-P7*.json'):
        t=read(f)
        if t['state']!='ended' or t.get('exit_code')!=0:continue
        if (PUBLISH/'complete'/f.name).is_file():ready+=1
        else:waiting+=1
    releasing=sp.run(['tmux','has-session','-t','=p04-delivery'],capture_output=True).returncode==0
    return dict(free_gib=round(free,2),release_completed=ready,unconfirmed=waiting,publisher_alive=releasing)
def seconds(stamp):return datetime.datetime.fromisoformat(stamp).timestamp()
def observe(i,r,child):
    k=key(i);file=J/(k+'.json');folder=HERE/k
    if not file.is_file():
        if r['stage']=='submitted' and child is not None and child.poll()is None:return
        chk(r['stage'] in ('pending','standby','not_needed') and not (HERE/(k+'.issued')).exists(),'unknown launch')
        return
    t=read(file)
    chk('checkpoint' in r and t['job']==k and t['runtime']==str(ROOT)
        and (HERE/(k+'.issued')).read_text().strip()==REV
        and t['command'][1:]==['-B','-u','-m','p07p.external',str(i),r['checkpoint']],'task identity')
    r.update(stage=t['state'],started=t.get('started'),pid=t.get('pid'))
    if t['state']!='ended':
        chk(Path('/proc',str(t['owner_pid'])).exists(),'lost W61 owner')
        if (folder/'status.json').is_file():
            state=read(folder/'status.json')
            r.update(active=state.get('active'),progress=state['status'],recorded=len(state['rows']))
        return
    chk(t['exit_code']==0,'worker exit '+str(t['exit_code']))
    f=folder/'result.json';v=read(f)
    chk(v['source']==REV and v['id']==k and not v['blocked'] and v['checkpoint']==r['checkpoint']
        and v['weights_sha']==r['weights'] and v['physical']+len(v['aliases'])+v['unissued']==v['positions']==24,
        'reconcile '+v['status'])
    if i==700:
        # Only technical checks. No threshold on learned score or relative performance.
        chk(v['status']=='complete' and sha(folder/'panel.json')==v['panel'],'pilot incomplete')
        panel=read(folder/'panel.json')
        for card in ('short_brake','hidden_hold'):
            h=panel['arms'][card]
            chk(len(h)==12 and v['policy_estimates'][card]['opportunity'],'pilot few arms')
            chk(h['i1']['event'].get('lift') is not None and h['w1']['event'].get('lift') is not None,
                'pilot policy must reach actual legal lift')
            changed=[p for label,p in panel['pairs'].items() if label.startswith(card+'-') and
                    p['applied_ctrl'] is not None and p['raw_fz'] is not None and p['raw_fz']>=10*p['applied_ctrl']]
            chk(changed,'no ordered command and response change')
    r.update(stage='done',ended=t['ended'],elapsed_s=seconds(t['ended'])-seconds(t['started']),
        active=None,progress=v['status'],physical=v['physical'],aliases=len(v['aliases']),unissued=v['unissued'],
        receipt=sha(f),lease=sha(file),recorded=v['physical'])
def admit(d,space):
    rows=d['rows'];now=time.time()
    waiting=[i for i in INDEX if rows[key(i)]['stage']=='standby']
    if not waiting:return
    ready=[i for i in INDEX if rows[key(i)]['stage']=='pending']
    if ready:return
    # Forecast from *complete* balanced 16-parent cohorts only.
    used=[]
    for start in (700,716,732):
        sub=[rows[key(i)] for i in range(start,start+16)]
        if all(r['stage']=='done' for r in sub):used.extend(sub)
    if len(used)<16:return
    block_s=16*sum(r['elapsed_s'] for r in used)/(len(used)*WIDTH)
    busy=sum(r['stage'] in LIVE for r in rows.values())
    tail=block_s*busy/32.
    possible=now+tail
    with_group=possible+block_s
    if now<TARGET and (not space['publisher_alive'] or space['free_gib']<125):return
    open_group=abs(with_group-TARGET)<abs(possible-TARGET)
    chosen=waiting[:16] if open_group else waiting
    chk(len(chosen)%16==0,'partial standby')
    d['admission'].append(dict(at=now,measured=len(used),seconds_per_16=block_s,
        expected_without=possible,expected_with=with_group,active=busy,upstream_release=space,
        cohort=chosen,admit=open_group))
    for i in chosen:rows[key(i)]['stage']='pending' if open_group else 'not_needed'
def main():
    chk(os.environ.get('CODEX_HOOK')=='0' and os.getenv('TMUX') and ROOT.name=='MCP-RL-p04-'+REV[:12]
        and REV==os.environ['P04_SHA'],'owner identity')
    D.mkdir(exist_ok=True);lock=(D/'owner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    reg=D/'plan.json';status=D/'status.json'
    plan=dict(source=REV,dependency=ORIGIN,owner='p07p-x',core=32,possible=64,per_parent=24,slots=3,
        target_optional_only='2026-12-15T16:00:00+08:00',terminate_at_target=False,resources=[1,4,0,4],
        factors=[factors(i) for i in INDEX],arms=json.loads(json.dumps(ARMS)),**FLAGS)
    if not reg.is_file():put(reg,plan)
    chk(read(reg)==plan,'registry drift')
    d=read(status) if status.exists() else dict(source=REV,plan=sha(reg),phase='waiting',issues={},admission=[],
        rows={key(i):dict(stage='pending' if i<732 else 'standby',parent=i)for i in INDEX},**FLAGS)
    chk(d['source']==REV and d['plan']==sha(reg),'status drift')
    if d.get('finished'):return
    kids={};rows=d['rows']
    while True:
        for p in kids.values():p.poll()
        for i in INDEX:
            k=key(i);r=rows[k]
            if r['stage'] in ('done','not_needed','reconcile'):continue
            try:observe(i,r,kids.get(k))
            except Exception as exc:r.update(stage='reconcile',why=repr(exc));d['issues'][k]=repr(exc)
        busy=[k for k,r in rows.items() if r['stage']in LIVE]
        if not d.get('ready'):
            try:
                source=read(TRAIN/'P7-queue/status.json')
                d['training']=dict(done=source['done'],total=len(source['rows']),active=source['active'],
                  held=source['held'],issues=source['issues'],at=source['at'])
                d['ready']=prior()
            except Exception as exc:d['issues']['P7']=repr(exc)
        others=[p.stem for p in J.glob('P04-dev-P7*.json') if p.stem not in rows and read(p)['state']!='ended']
        space=snapshot_space()
        held=(D/'HOLD').exists() or space['free_gib']<100
        if d.get('ready') and not d['issues'] and not held and not others:
            if rows[key(700)]['stage']=='done':
                d['phase']='main'
                admit(d,space)
                allowed=INDEX
            else:
                d['phase']='pilot';allowed=[700]
            for i in allowed:
                if len(busy)>=WIDTH:break
                k=key(i);r=rows[k]
                if r['stage']!='pending':continue
                chk(not (J/(k+'.json')).exists() and not (HERE/k).exists() and
                    not list(ROOT.parent.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'occupied '+k)
                r.update(stage='submitted',issued=time.time(),checkpoint=d['ready']['checkpoint'],weights=d['ready']['weights'])
                put(status,d)
                cmd=['bash','scripts/p04/launch.sh',k,*map(str,plan['resources']),'p07p.external',str(i),r['checkpoint']]
                kids[k]=sp.Popen(cmd,cwd=ROOT,env=dict(os.environ,CODEX_HOOK='0',P04_SHA=REV,CUDA_VISIBLE_DEVICES='',
                                      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                busy.append(k)
                print(time.time(),k,kids[k].pid,flush=True)
        d.update(at=time.time(),space=space,held=held,active=busy,other_ppo=others,
                 done=sum(r['stage']=='done'for r in rows.values()),
                 skipped=sum(r['stage']=='not_needed'for r in rows.values()),
                 standby=sum(r['stage']=='standby'for r in rows.values()),
                 recorded=sum(r.get('recorded',0)for r in rows.values()))
        if not busy and (d['issues'] or d['done']+d['skipped']==64):
            put(status,dict(d,finished=time.time(),phase='inspect' if d['issues'] else 'complete'));return
        put(status,d);time.sleep(20)
if __name__=='__main__':main()
