"""P07 run-scoped manager health and final manifest. No model, no raw-data deletion."""
from p07.common import *
import fcntl,time,shutil,statistics,collections
from p06 import watch as old
F={
 'rigid':'ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52',
 'final':'9f76df7e895da1aff2b50f86c90fd88646ac92a0',
 'comparison':'9f76df7e895da1aff2b50f86c90fd88646ac92a0',
 'aged':'dcd7339d1b36494494e4f1b9f7b63c019a7b56aa',
 'external':'dcd7339d1b36494494e4f1b9f7b63c019a7b56aa',
 'grid':'18f75006b39a25fac46bafabd0a1485c57631ddc',
 'feedback':'121ee7ec79fa337566346396ad3f579b55d41a43',
 'P7':'792db30258079f79e528f7cbc3c2a3ed061442b0'}
BOOK=W/'P07-run'
D=BASE/'P04-release-20261212-d57'
def folders(k):
    r=BASE/('MCP-RL-p04-'+F[k][:12])
    line='P7-queue' if k=='P7' else 'p07j-'+k if k in ('grid','feedback') else 'S7-'+k
    folder=r/'work/p04'/line
    cmd='export PYTHONDONTWRITEBYTECODE=1 CODEX_HOOK=0 P04_SHA='+F[k]+'; export PYTHONPATH="$PWD/scripts:$PYTHONPATH"; '
    if k in ('grid','feedback'):
        return r,folder,POOL.parent/('p07j-'+k+'.lock'),line,'bash scripts/p07j/start.sh '+k+' '+F[k]
    if k=='P7':
        return r,folder,folder/'owner.lock','p07p-queue',cmd+'exec work/envs/d57/bin/python -B -u -m p07p.queue >>work/p04/P7-queue.log 2>&1'
    return r,folder,POOL.parent/('p07-scale-'+k+'.lock'),'p07-'+k,cmd+f'exec work/envs/d57/bin/python -B -u -m p07.queue {k} >>work/p04/S7-{k}.log 2>&1'

def info(k):
    r,f,lock,name,cmd=folders(k)
    v=read(f/'status.json')
    check(v['source']==F[k] and v.get('plan',v.get('plan_sha'))==sha(f/'plan.json'),'plan/identity '+k)
    cnt=collections.Counter();ambiguous=[];progress={}
    for key,t in v['rows'].items():
        tag=key if key.startswith('P04-dev-') else PREFIX+key
        u=t.get('stage',t.get('state'));cnt[u]+=1
        if u in ('done','failed','blocked','inspect','reconcile'):continue
        tr=POOL/(tag+'.json')
        issue=r/'work/p04'/(tag+'.issued')
        if u=='pending':
            if tr.exists() or issue.exists():ambiguous.append(tag)
            continue
        if not tr.is_file()or not issue.is_file():ambiguous.append(tag);continue
        j=read(tr)
        if j['runtime']!=str(r) or issue.read_text().strip()!=F[k]:ambiguous.append(tag);continue
        if j['state']=='ended':continue
        pid=j['pid'] if j['state']=='running' else j['owner_pid']
        if not Path('/proc',str(pid)).exists():ambiguous.append(tag)
        loc=r/'work/p04'/tag
        row={'lease':j['state'],'pid':pid}
        if (loc/'live.json').is_file():
            a=read(loc/'live.json')
            for key in ('update','step','phase','at','elapsed_s','samples_s','optimizer_steps','actor_delta','loss','decoder_delta','trunk_delta','last_update_s'):
                if key in a:row[key]=a[key]
        if (loc/'status.json').is_file():
            s=read(loc/'status.json');row.update(branch=s.get('active'),n=len(s.get('rows',{})))
        progress[tag]=row
    return dict(finished=bool(v.get('finished')),session=old.live(name),
                held=(f/'HOLD').exists()or (r/'work/p04/S7-HOLD').exists(),states=dict(cnt),
                errors=v.get('issues',{}),active=progress,unresolved=ambiguous)

def health():
    lines={k:info(k) for k in F}
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True)
    used,total,percent,power=map(float,gpu.split(','))
    cg=Path('/sys/fs/cgroup')
    def field(f):return {k:int(y)for k,y in (t.split()for t in (cg/f).read_text().splitlines())}
    m=field('memory.stat')
    ram=(int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text())+m['inactive_file'])/2**30
    return dict(at=now(),queues=lines,free_disk_gib=round(shutil.disk_usage(BASE).free/2**30,1),
                free_ram_gib=round(ram,2),cpu_usec=field('cpu.stat')['usage_usec'],mono=time.monotonic(),
                gpu=dict(used_mib=used,total_mib=total,util_pct=percent,power_W=power),
                uploaded_s6=len(list((D/'complete').glob('P04-dev-S6-*.json'))),
                uploaded_p07=len(list((D/'complete').glob('P04-dev-?7-*.json'))),
                delivery=old.live('p04-delivery'),deadline=None)

def revive(k):
    if k=='delivery':return old.revive('delivery')
    r,f,lock,name,cmd=folders(k)
    if old.live(name) or not old.free_lock(lock) or not old.clean(r):return False
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=r,text=True).strip()!=F[k]:return False
    current=info(k)
    if current['errors'] or current['finished'] or current['held'] or current['unresolved']:return False
    subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(r),cmd],check=True)
    return True

def scale(v,state):
    # Use sum of observed decision throughput over matched uninterrupted
    # intervals. Extra lanes are never opened based on low memory alone.
    q=v['queues'];t=q['rigid'];f=folders('rigid')[1]/'width'
    if t['finished'] or t['held'] or t['errors'] or not t['session'] or t['unresolved']:return
    if any(not q[k]['finished'] for k in ('final','aged','comparison')):return
    if (BOOK/'FIXED').exists() or v['free_disk_gib']<100:return
    active=t['active'];prev=state.get('last',{})
    state['last']={k:(a.get('update',0),a.get('elapsed_s',0)) for k,a in active.items()}
    rate=0.
    if set(prev)!=set(active) or not all('-gait-' in k for k in active):return
    n=len(active)
    if n not in (4,6,8) or n!=state['width'] or state.get('locked'):return
    if any(q[k]['active'] for k in ['external']):return
    for k,a in active.items():
        u=a.get('update',0)-prev[k][0];dt=a.get('elapsed_s',0)-prev[k][1]
        if u<=0 or dt<=0:return
        rate+=16384*u/dt
    samples=state['rates'].setdefault(str(n),[])
    samples.append(round(rate,2))
    if len(samples)<4:return
    med=statistics.median(samples[-4:])
    if n!=4 and med<1.03*state['best_rate']:
        target=state['best_width'];state['locked']=True
    elif n<8:
        if v['free_ram_gib']<14 or v['gpu']['total_mib']-v['gpu']['used_mib']<14000 or v.get('cpu',25)>19:return
        target=n+2;state.update(best_rate=med,best_width=n)
    else:
        target=8;state.update(locked=True,best_rate=med,best_width=n)
    if f.exists() and int(f.read_text())!=n:
        state['locked']=True;return
    if n!=target:
        tmp=f.with_name('width.swap');tmp.write_text(str(target));tmp.replace(f)
        state['changes'].append([now(),n,target,med])
    state['width']=target

def report(out,rev):
    counts={};items={};models={};performance=[];gait={}
    for k in F:
        r,f,_,_,_=folders(k);doc=read(f/'status.json')
        check(doc.get('finished') and doc['source']==F[k], 'requires terminal queue '+k)
        counts[k]=info(k)['states']
        for label,t in doc['rows'].items():
            tag=label if label.startswith('P04-dev-')else PREFIX+label
            item=dict(line=k,state=t.get('stage',t.get('state')))
            items[tag]=item
            if item['state']!='done':continue
            ticket=POOL/(tag+'.json');j=read(ticket);loc=Path(j['runtime'])/'work/p04'/tag
            name='receipt.json'if k in ('rigid','final','comparison','aged','external')else 'result.json'
            data=read(loc/name)
            check(j['state']=='ended'and j['exit_code']==0 and (loc.parent/(tag+'.issued')).read_text().strip()==data['source'],'source '+tag)
            item.update(source=data['source'],ticket_sha=sha(ticket),receipt_sha=sha(loc/name))
            if k=='rigid' and label.startswith('panel-'):
                performance.append(dict(arm=data['arm'],seed=data['seed'],panel=data['panel'],**data['stops']))
            if k=='rigid' and label.startswith('gait-'):
                gait.setdefault(str(data['seed']),[]).append([data['initial_sha256'],data['schedule_sha256']])
            if k in ('final','comparison'):
                models[label]=dict(steps=data['optimizer_steps'],hash=data['weight_digest'],
                     dataset=data['config']['corpus']['dataset'],schedule=data['config']['schedule'],
                     initial=data['config']['initial'],test=data['summary']['test'])
            if k in ('grid','feedback','P7'):
                for x in ('status','successes','planned','unissued','accepted_steps','n','eligible'):
                    if x in data:item[x]=data[x]
    put(out/'registry.json',items);put(out/'predictors.json',models);put(out/'panels.json',performance)
    checks={s:len(v)==4 and len(set(map(tuple,v)))==1 for s,v in gait.items()}
    put(out/'manager.json',read(BOOK/'state.json'))
    return dict(ok=True,counts=counts,gait_seed_identity=checks,panels=len(performance),models=len(models),
                protocol='Endpoint inventory. No additional physics. Failed, skipped and unissued jobs remain separately visible.',
                selection='frozen endpoints only',new_updates=0,simulation_steps=0)

def finish_old_observer(state):
    # The S6 observer keeps historical errors forever. Retire only when all S6
    # queues have finished, all their accepted uploads have verified proofs,
    # and this manager has taken over delivery liveness. Never stop delivery.
    if state.get('retired_s6') or not old.live('p06-watch') or not old.live('p04-delivery'):return
    receipts=list((D/'complete').glob('P04-dev-S6-*.json'))
    if len(receipts)!=183:return
    tickets=[p for p in POOL.glob('P04-dev-*.json') if p.stem.split('-')[2]in ('S6','J6','J6I','J6A')]
    if not tickets or any(read(p)['state']!='ended' for p in tickets):return
    expected={p.stem for p in tickets if read(p)['exit_code']==0}
    if len(expected)!=229:return
    for k in expected:
        pr=D/'complete'/(k+'.json')
        if not pr.is_file():return
        val=read(pr)
        if val['ticket_sha256']!=sha(POOL/(k+'.json')) or not val['assets'] or not all(a['state']=='uploaded' and len(a['sha256'])==64 for a in val['assets']):return
    d=BASE/'MCP-RL-p04-40bdce9206eb/work/p04/night-health'
    z=read(d/'latest.json')
    if z['active'] or not z['queues'] or not all(i['finished']and not i['live']for i in z['queues'].values()):return
    if (d/'STOP').exists():return
    with (d/'STOP').open('x')as f:f.write('P07 active manager, S6+J6 delivered, old observer only. '+now()+'\n')
    state['retired_s6']=now()

def runloop():
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('TMUX') and ROOT.name=='MCP-RL-p04-'+revision()[:12],'scope')
    BOOK.mkdir(exist_ok=True)
    handle=(POOL.parent/'P07-manager.lock').open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=BOOK/'state.json';last=BOOK/'latest.json'
    state=read(path) if path.exists()else dict(start=now(),restored={},missing={},scale=dict(rates={},width=4,changes=[]))
    put(path,state)
    while not (BOOK/'STOP').exists():
        try:
            v=health()
            if last.exists():
                prior=read(last)
                v['cpu']=round((v['cpu_usec']-prior['cpu_usec'])/1e6/max(.01,v['mono']-prior['mono']),2)
            queues=v['queues']
            todo=[k for k,r in queues.items() if not(r['finished'] or r['session'] or r['held'] or r['errors'] or r['unresolved'])]
            if not v['delivery'] and not (D/'finish').exists():todo.append('delivery')
            if not (BOOK/'HOLD').exists() and v['free_disk_gib']>90:
                for k in [*F,'delivery']:
                    state['missing'][k]=state['missing'].get(k,0)+1 if k in todo else 0
                    if state['missing'][k]>=2 and state['restored'].get(k,0)<2 and revive(k):
                        state['restored'][k]=state['restored'].get(k,0)+1
                scale(v,state['scale'])
                if not all(z['finished'] for z in queues.values()):finish_old_observer(state)
            terminal=all(i['finished']for i in queues.values())
            if terminal and not (BOOK/'HOLD').exists():
                job=PREFIX+'report';ticket=POOL/(job+'.json')
                if not state.get('submitted') and not ticket.exists() and not list(BASE.glob('MCP-RL-p04-*/work/p04/'+job+'.issued')) and v['free_disk_gib']>90:
                    state['submitted']=now();put(path,state)
                    subprocess.Popen(['bash','scripts/p04/launch.sh',job,'1','2','0','1','p07.pulse','report'],
                                     cwd=ROOT,env=dict(os.environ,P04_SHA=revision(),CODEX_HOOK='0'))
                if ticket.exists():
                    x=read(ticket)
                    if x['state']=='ended':
                        state.update(finished=now(),report_exit=x['exit_code'])
            put(path,state);put(last,v)
            with (BOOK/'history.jsonl').open('a')as f:f.write(json.dumps(v,allow_nan=False)+'\n')
            print(v['at'],v['gpu'],v.get('cpu'),v['free_ram_gib'],todo,str(state['scale']['width']),flush=True)
            if state.get('finished'):break
        except Exception:
            print(now(),traceback.format_exc(),flush=True)
        time.sleep(90)
if __name__=='__main__':
    if sys.argv[1:]==['report']:run('report',report)
    elif sys.argv[1:]==['run']:runloop()
    else:print(json.dumps(health()))
