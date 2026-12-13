"""Finite P06 extension on D57. Shanghai target controls admission of extra work only.
The original actors and committed replications finish regardless of wall-clock time."""
from p06.common import *
from p06.queue import inspect,prereq
import fcntl,time,shutil
TARGET=datetime.datetime(2026,12,14,15,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()
ARMS=('both','base','exchange','predict')
MODELS=('joint','age','blend','plain')
MANDATORY=(7814,7815)
EXTRA=(7816,7817,7818,7819)
LAGS=(1,9,3,10,5,11,7,12)
SEEDS=(7661,7662,7663)
def job(name,kind,module,args,res,needs=(),cohort=None):
    return dict(id=name,kind=kind,module='p06.'+module,args=list(map(str,args)),resources=res,needs=list(needs),
                cohort=cohort,state='standby' if cohort else 'pending')
def manifest():
    rows=[]
    for n in MANDATORY+EXTRA:
        cohort='repeat-'+str(n) if n in EXTRA else None
        for a in ARMS:
            tag=f'gait-{a}-{n}'
            rows.append(job(tag,'train','train',[a,n],[2,4,5500,1],cohort=cohort))
            for panel in ('now','lag30','straight'):
                rows.append(job(f'panel-{a}-{n}-{panel}','eval','panel',[a,n,panel],[2,6,6000,2],[tag],cohort))
    for a in ('prior',*MODELS):
        for n in SEEDS:
            deps=[] if a=='prior' else [f'fusion-{a}-{n}']
            rows.append(job(f'delay-{a}-{n}','scan','delay',[a,n,-1],[1,3,5000,1],deps))
    for lag in LAGS:
        for n in SEEDS:
            rows.append(job(f'delay-native-{n}-{lag}','extra','delay',['native',n,lag],[1,3,5000,1],
                            [f'fusion-{a}-{n}'for a in MODELS],'sweep-'+str(lag)))
    check(len({r['id'] for r in rows})==len(rows),'identity')
    return {r['id']:r for r in rows}
def ended(r):return r['state']in ('done','failed','blocked','not_needed')
def present(row):return row['state']in ('running','issued','waiting')
def health(directory):
    return read(BASE/('MCP-RL-p04-'+directory.split('/')[0])/'work/p04'/directory.split('/')[1]/'status.json')
def admit(rows,group,t,est,ledger):
    targets=[v for v in rows.values() if v['cohort']==group]
    check(targets and all(v['state']=='standby' for v in targets),'cohort admission')
    for r in targets:r['state']='pending'
    ledger.append(dict(group=group,at=now(),remaining_h=(TARGET-t)/3600,expected_h=est/3600,items=len(targets)))
def choose(rows,t,ledger,original):
    # Predefined safety reserve. No scores influence which seed is opened.
    spare=[r for r in rows.values()if r['state']=='standby']
    if not spare:return
    if t>=TARGET:
        for r in spare:r.update(state='not_needed',reason='reserve was not opened before the requested horizon')
        return
    if not original:return
    # Launch in balanced four-arm seed cohorts only. On a busy device wait
    # for original training and outstanding actor evaluations before adding large blocks.
    if any(not ended(v)and v['state']!='standby' for v in rows.values()):return
    seconds=[v['live']['elapsed_s'] for v in rows.values() if v['kind']=='train' and v['state']=='done' and v.get('live',{}).get('elapsed_s')]
    estimate=max(6000.,sum(seconds[-4:])/4 if len(seconds)>=4 else 8400.)+720.
    if t+estimate<=TARGET:
        for n in EXTRA:
            group='repeat-'+str(n)
            if any(v['cohort']==group for v in spare):
                admit(rows,group,t,estimate,ledger);return
    for lag in LAGS:
        group='sweep-'+str(lag)
        if any(v['cohort']==group for v in spare):
            admit(rows,group,t,1500.,ledger);return
    # If all short cohorts ran unusually quickly, do not leave a long idle gap.
    if TARGET-t>3600 and spare:
        admit(rows,spare[0]['cohort'],t,estimate,ledger);return
    for r in spare:r.update(state='not_needed',reason='all short sweeps complete, insufficient time to open another full seed')
def prereqs(row):
    for tag in row['needs']:
        f=POOL/(PREFIX+tag+'.json')
        if not f.exists() or read(f)['state']!='ended':return False
        if read(f).get('exit_code')!=0:
            row.update(state='blocked',error='dependency failed '+tag);return False
        if not prereq(tag):return False
    return True
def loop():
    rev=revision();directory=W/'S6-night';directory.mkdir(exist_ok=True)
    check(ROOT.name=='MCP-RL-p04-'+rev[:12] and os.environ['TMUX'] and os.environ.get('CODEX_HOOK')=='0','scope')
    owner=(directory/'runner.lock').open('a');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=directory/'plan.json';status=directory/'status.json'
    spec=dict(source=rev,target='2026-12-14T15:00:00+08:00',terminate_at_target=False,jobs=manifest())
    if not plan.exists():put(plan,spec)
    check(read(plan)==spec,'changed launch plan')
    doc=read(status)if status.exists()else dict(source=rev,line='night',started=now(),rows=manifest(),admission=[],
        target=spec['target'],deadline=None,plan_sha=sha(plan))
    check(doc['plan_sha']==sha(plan),'drift')
    rows=doc['rows'];procs={}
    while True:
        for k,r in rows.items():
            if ended(r)or r['state']=='standby':continue
            try:
                inspect(r)
                if r['state']=='issued' and k in procs and procs[k].poll()is not None:raise RuntimeError('launch ended without lease')
            except Exception as e:r.update(state='failed',error=repr(e))
        for p in procs.values():p.poll()
        base=health('be0690138246/S6-gait');panel=health('1a7147be34cc/S6-panel')
        readout=health('9f1fed2e257d/S6-readout');fusion=health('e2ed9bb7033f/S6-fusion')
        gait_closed=bool(base.get('finished'))
        closed=all(v.get('finished')for v in (base,panel,readout,fusion))
        free=shutil.disk_usage(W).free/2**30
        held=free<90 or (directory/'HOLD').exists()
        if not held:
            choose(rows,time.time(),doc['admission'],closed)
            for kind,cap in [('train',4),('eval',1),('scan',1),('extra',1)]:
                if kind=='train'and not gait_closed:continue
                if kind=='eval' and not panel.get('finished'):continue
                if sum(present(r)for r in rows.values()if r['kind']==kind)>=cap:continue
                for k,r in rows.items():
                    if r['kind']!=kind or r['state']!='pending':continue
                    try:
                        if not prereqs(r):continue
                        name=PREFIX+k
                        check(not(POOL/(name+'.json')).exists() and not list(BASE.glob('MCP-RL-p04-*/work/p04/'+name+'.issued')),'duplicate issue')
                        r.update(state='issued',at=now());put(status,doc)
                        cmd=['bash','scripts/p04/launch.sh',name,*map(str,r['resources']),r['module'],*r['args']]
                        procs[k]=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,P04_SHA=rev,CODEX_HOOK='0'))
                        print(now(),k,'assigned',flush=True)
                    except Exception as e:r.update(state='blocked',error=repr(e))
                    break
        doc.update(at=now(),held=held,free_gib=round(free,1),gait_closed=gait_closed,original_complete=bool(closed),
                   done=sum(v['state']=='done'for v in rows.values()),issues={k:v.get('error')for k,v in rows.items()if v['state']in ('failed','blocked')})
        put(status,doc)
        if all(ended(r)for r in rows.values()):
            put(status,dict(doc,finished=now()));return
        time.sleep(12)
if __name__=='__main__':loop()
