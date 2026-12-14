"""Finite D57 DAG. Immutable ticket identity, receipts separate from scientific outcomes."""
from p07.common import *
import fcntl,time,collections,shutil
END={'done','failed','blocked'}
ACTIVE={'issued','running','waiting'}

def plan(line):
    jobs=[]
    def add(label,mod,args,cost,needs=()):
        jobs.append(dict(id=label,module='p07.'+mod,args=list(map(str,args)),cost=cost,needs=list(needs)))
    if line=='rigid':
        for s in range(7911,7917):
            for arm in ('predict','events','band','coupled'):
                tag=f'gait-{arm}-{s}'
                add(tag,'gait',[arm,s],[1,4,4400,1])
                for p in ('now','lag30','straight'):
                    add(f'panel-{arm}-{s}-{p}','panel',[arm,s,p],[1,6,5600,2],[tag])
    elif line=='corpus':
        add('corpus','corpus',[],[2,7,0,2])
    elif line=='final':
        for seed in (7661,7662,7663):
            for arm in ('plain','role','action','joint'):
                tag=f'final-{arm}-{seed}'
                req=['corpus']+([f'sealed-{arm}'] if seed==7661 else [f'final-{arm}-7661'])
                add(tag,'force',[arm,seed],[1,6,10240,2],req)
    elif line=='comparison':
        for seed in (7661,7662,7663):
            for arm,gpu in [('independent',8192),('tiny',6144),('full',15360)]:
                add(f'compare-{arm}-{seed}','comparison',[arm,seed],[1,7,gpu,2],['corpus','final-joint-7661'])
    elif line in ('aged','external'):
        if line=='external':add('external-data','external',['data'],[1,4,0,1],['corpus','grid_ready'])
        for seed in (7661,7662,7663):
            for arm in ('plain','role','action','joint','independent','tiny','full'):
                prefix='final' if arm in ('plain','role','action','joint') else 'compare'
                src=f'{prefix}-{arm}-{seed}'
                if line=='aged':
                    add(f'aged-{arm}-{seed}','stress',[arm,seed],[1,5,8192,1],['stress-data',src])
                else:
                    add(f'external-{arm}-{seed}','external',['score',arm,seed],[1,6,6144,1],['external-data',src])
    else:raise ValueError(line)
    assert len(set(t['id']for t in jobs))==len(jobs)
    return jobs

def audit(row,rev):
    task=PREFIX+row['id'];f=POOL/(task+'.json')
    if not f.exists():return
    j=read(f); d=W/task
    check(j['job']==task and Path(j['runtime'])==ROOT and j['command'][1:]==['-B','-u','-m',row['module'],*row['args']],'lease identity')
    check((W/(task+'.issued')).read_text().strip()==rev,'issue mismatch')
    if j['state']!='ended':
        check(j['state']in ('waiting','running'),'unknown lease')
        row['state']=j['state']
        if (d/'live.json').exists():
            snap=read(d/'live.json')
            row['live']={k:snap[k] for k in ('update','step','phase','at','elapsed_s','decisions_s','last_update_s','reserved','samples_s','loss','optimizer_steps','trunk_delta','decoder_delta') if k in snap}
        return
    check(j['exit_code']==0,'W61 exit '+str(j['exit_code']))
    _,r=complete(task)
    check(r['source']==rev and all(sha(d/k)==v for k,v in r['files'].items()),'artifact drift')
    row.update(state='done',end=now(),receipt=sha(d/'receipt.json'))
    if row['module']=='p07.panel':row['score']=r['stops']['exchange_joint']
    if row['module']=='p07.gait':
        check(r['training_complete'] and r['update']==512 and r['physics_steps']==838860800,'budget')
        row['seed_check']=[r['initial_sha256'],r['schedule_sha256']]

def supply(tag,rows):
    if tag=='grid_ready':
        f=BASE/'MCP-RL-p04-18f75006b39a/work/p04/p07j-grid/status.json'
        v=read(f)
        if v.get('issues'):return 'failed'
        return 'done' if v.get('done')==16 and v.get('finished') and v.get('outcome')=='complete' else 'pending'
    if tag.startswith('sealed-'):
        name=PREFIX+'forecast-'+tag[7:]+'-7661'
        ticket=POOL/(name+'.json')
        if not ticket.is_file():return 'pending'
        j=read(ticket)
        if j['state']!='ended':return 'pending'
        root=Path(j['runtime'])
        err=root/'work/p04'/name/'error.json'
        if j['exit_code']!=1 or not err.is_file():return 'failed'
        e=read(err)
        return 'done' if 'time_ms' in e['message'] and 'multiple values' in e['message'] else 'failed'
    if tag in rows:return rows[tag]['state']
    f=POOL/(PREFIX+tag+'.json')
    if not f.exists():
        line={'compare':'comparison','final':'final','stress':'stress'}.get(tag.split('-')[0])
        status=BASE/'MCP-RL-p04-9f76df7e895d/work/p04'/('S7-'+str(line))/'status.json'
        if line and status.is_file() and read(status)['rows'].get(tag,{}).get('state') in ('failed','blocked'):
            return 'failed'
        return 'pending'
    j=read(f)
    if j['state']!='ended':return 'pending'
    if j.get('exit_code')!=0:return 'failed'
    d,r=complete(PREFIX+tag)
    return 'done' if r['ok'] else 'failed'

def launch(row,rev):
    name=PREFIX+row['id']
    check(not (POOL/(name+'.json')).exists() and not list(BASE.glob('MCP-RL-p04-*/work/p04/'+name+'.issued')),'occupied')
    cmd=['bash','scripts/p04/launch.sh',name,*map(str,row['cost']),row['module'],*row['args']]
    return subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,P04_SHA=rev,CODEX_HOOK='0'))

def cap(line,rows):
    if line=='corpus':return 1
    fst=next(iter(rows.values()))
    if line=='aged':return 1
    if fst['state']in ('blocked','failed'):return 0
    if fst['state']!='done'and not (fst.get('live',{}).get('update',0) or fst.get('live',{}).get('step',0)):return 1
    if line in ('final','comparison'):
        rec=fst.get('live',{})
        if fst['state']!='done' and (rec.get('optimizer_steps',0)<4 or min(rec.get('trunk_delta',0),rec.get('decoder_delta',0))<=0):return 1
        return 4 if line=='final' else 3
    if line in ('aged','external'):return 1 if line=='aged' else 2
    # Once the second pool is ready give it its four places, never kill an active simulation.
    shadow=W/'S7-rigid'/'width'
    return max(1,min(8,int(shadow.read_text()))) if shadow.is_file() else 4

def loop(line):
    rev=revision()
    check(ROOT.name=='MCP-RL-p04-'+rev[:12] and os.environ.get('TMUX')and os.environ['CODEX_HOOK']=='0','scope')
    jobs=plan(line)
    for r in jobs:check((HERE/(r['module'].split('.')[-1]+'.py')).is_file(),'missing worker')
    dest=W/('S7-'+line);dest.mkdir(exist_ok=True)
    lock=(POOL.parent/('p07-scale-'+line+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    f=dest/'status.json';spec=dest/'plan.json'
    if not spec.exists():put(spec,jobs)
    check(read(spec)==jobs,'manifest drift')
    d=read(f) if f.exists() else dict(line=line,source=rev,started=now(),plan=sha(spec),deadline=None,rows={r['id']:dict(r,state='pending')for r in jobs})
    check(d['source']==rev and d['plan']==sha(spec),'source drift')
    rows=d['rows'];processes={}
    def save():
        d.update(at=now(),counts=dict(collections.Counter(j['state']for j in rows.values())),issues={k:j['error']for k,j in rows.items()if 'error'in j})
        put(f,d)
    save()
    while True:
        for k,r in rows.items():
            if r['state']not in ACTIVE:continue
            try:
                audit(r,rev)
                if r['state']=='issued' and k in processes and processes[k].poll()is not None:
                    check((POOL/(PREFIX+k+'.json')).exists(),'launcher ended before lease')
            except Exception as e:r.update(state='failed',error=repr(e),end=now())
        for p in processes.values():p.poll()
        live=[r for r in rows.values()if r['state']in ACTIVE]
        width=cap(line,rows)
        d.update(width=width,held=(dest/'HOLD').exists()or (W/'S7-HOLD').exists(),free_gib=round(shutil.disk_usage(BASE).free/2**30,1))
        # Repeated technical rejection isolates its module; downstream records stay explicitly unissued.
        faults=collections.Counter(j['module'] for j in rows.values()if j['state']=='failed')
        ready=[]
        for k,r in rows.items():
            if r['state']!='pending':continue
            deps=[supply(t,rows)for t in r['needs']]
            if 'failed' in deps or 'blocked' in deps:r.update(state='blocked',error='dependency not released');continue
            if faults[r['module']]>=2 or width==0:r.update(state='blocked',error='technical isolation');continue
            if all(a=='done'for a in deps):ready.append(r)
        if line=='final'and rows['final-plain-7661']['state']=='pending':
            ready=[v for v in ready if v['id']=='final-plain-7661']
        if not d['held'] and d['free_gib']>90 and len(live)<width and ready:
            # Give completing actors prompt evaluation while retaining training concurrency.
            panels=sum(z['module']=='p07.panel'for z in live)
            r=next((v for v in ready if v['module']!='p07.panel' or panels<2),ready[0])
            r.update(state='issued',issued=now());save()
            try:
                processes[r['id']]=launch(r,rev)
                print(now(),r['id'],'assigned',flush=True)
            except Exception as e:r.update(state='blocked',error=repr(e))
        save()
        if all(r['state']in END for r in rows.values()):
            d.update(finished=now());save();break
        time.sleep(6)

if __name__=='__main__':loop(sys.argv[1])
