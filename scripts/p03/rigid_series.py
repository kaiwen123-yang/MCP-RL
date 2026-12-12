"""Finite E08/E09 dispatcher. The original W61 lease is the only resource allocator."""
from pathlib import Path
import os,sys,json,hashlib,time,fcntl
import subprocess as sp
import statistics as stat
from p02x.resident import put,read,FLAGS,ROOT,head
from p02x.ladder import sha
BASE=ROOT.parent
STORE=ROOT/'work/p03/rigid-series'
POOL=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
E08='d135489f0bcedda1ff91a29215b1af9a01780b9b'
E09='339f26553b459efa67700b8da4f29adf2c37d5fd'
EVAL=E09
SEEDS=(7313,7314,7315,7316)
COMMANDS=('track','recover','mirror','nocue','sync')
TASKS={}
def root(rev):return BASE/('MCP-RL-p03-'+rev[:12])
def record(ident,revision,module,args,dep=None,step=None,train=False,existing=False):
    key='P03-dev-'+ident
    assert key not in TASKS
    TASKS[key]=dict(rev=revision,module=module,args=list(map(str,args)),depends=dep,step=step,train=train,existing=existing)
    return key
def pair(seed):
    for act in (('straight','speed') if seed%2 else ('speed','straight')):
        name=f'{act}-{seed}'
        key=record('E08-'+name,E08,'p03.e08',[act,seed],train=True,existing=seed==7313)
        record('E08eval-'+name+'-128',head(),'p03.rigid_series',['early',act,seed],key,128)
def suite(arm,seed):
    name=f'{arm}-{seed}'
    k=record('E09-'+name,E09,'p03.cmd_train',[arm,seed],train=True)
    for epoch in (128,512):
        record(f'E09eval-{name}-{epoch}',EVAL,'p03.cmd_eval',[arm,seed,epoch,'--train-root',root(E09)],k,epoch)
def graph():
    pair(7313)
    # Complete the main command contrast before further rigid replications.
    for seed,order in [(7321,COMMANDS),(7322,COMMANDS[::-1]),(7323,('recover','sync','track','nocue','mirror'))]:
        for arm in order:suite(arm,seed)
        pair(seed-7)
    assert sum(x['train'] for x in TASKS.values())==23 and len(TASKS)==61
    record('rigid-comparison',head(),'p03.rigid_comparison',[])
def data(k):return root(TASKS[k]['rev'])/'work/p03'/k
def records(p):
    if not p.exists():return []
    with p.open('rb') as f:return [json.loads(s) for s in f if s.endswith(b'\n')]
def checkpoint(k,step):
    folder=data(k)
    for r in records(folder/'progress.jsonl'):
        if r['update']==step and 'checkpoint' in r:
            ck=r['checkpoint']
            assert r['source']==TASKS[k]['rev'] and sha(folder/ck['name'])==ck['sha256']
            return r
    return None
def early(arm,seed):
    from p03.e08 import evaluate,qualification
    assert os.environ.get('W61_SLOTS') and qualification()['passed']
    key=f'P03-dev-E08-{arm}-{seed}';path=root(E08)/'work/p03'/key
    rec,=[r for r in records(path/'progress.jsonl') if r['update']==128]
    assert rec['source']==E08 and rec['optimizer_steps']==4096
    place=ROOT/'work/p03'/f'P03-dev-E08eval-{arm}-{seed}-128'
    result=evaluate(arm,seed,rec,early_path=path,early_out=place)
    put(place/'summary.json',dict(result,source=head(),seed=seed,arm=arm,training_source=E08,
                       training=str(path),checkpoint_update=128,passed=False,**FLAGS))
    print(json.dumps(result))
END=('done','reconcile','blocked')
def observe(key,row):
    entry=POOL/(key+'.json')
    if not entry.exists():return
    t=read(entry);spec=TASKS[key]
    assert t['job']==key and Path(t['runtime'])==root(spec['rev'])
    assert t['command'][1:]==['-B','-u','-m',spec['module'],*spec['args']]
    d=data(key)
    row.update(state=t['state'],pid=t.get('pid'),slots=t.get('slots'),output=str(d),ticket=str(entry))
    for f in ('live.json','status.json'):
        if (d/f).exists():
            s=read(d/f)
            row.update({q:s[q] for q in ('update','actor_delta','physics_steps','policy_decisions','panel','first_warning') if q in s})
    if t['state']=='ended':
        ref='summary.json'
        if spec['train']:ref='assessment.json' if key.startswith('P03-dev-E08-') else 'receipt.json'
        path=d/ref
        row.update(exit_code=t['exit_code'],lease_sha=sha(entry))
        if not path.exists() or t['exit_code']:
            row.update(state='reconcile',reason='technical stop, no replay');return
        r=read(path)
        if spec['train']:
            a=read(d/'receipt.json')
            assert a['update']==512 and a['policy_decisions']==8388608 and a['physics_steps']==838860800
            assert checkpoint(key,512)
            row.update(policy_decisions=a['policy_decisions'],physics_steps=a['physics_steps'])
        row.update(state='done',receipt=str(path),sha256=sha(path))
    elif not (Path('/proc')/str(t['owner_pid'])).exists():
        row.update(state='reconcile',reason='lease owner missing')
def throughput():
    first=records(data('P03-dev-E08-straight-7313')/'progress.jsonl')
    second=records(data('P03-dev-E08-speed-7313')/'progress.jsonl')
    def med(rows):return stat.median(r['last_update_s'] for r in rows)
    single=med(first[1:19]);a=med(first[24:37]);b=med(second[2:15])
    factor=(1/a+1/b)*single
    return dict(single_seconds=single,pair_seconds=[a,b],ratio=factor,threshold=1.05,
        shared_streams=2 if factor>=1.05 else 1,comparison='original update ids 2-19 vs 25-37 and 3-15')
def launch(k,row,state):
    t=TASKS[k];where=root(t['rev'])
    gpu=0 if k=='P03-dev-rigid-comparison' else (23376 if t['train'] else 16000)
    ram=(5 if t['module']=='p03.e08' else 6) if t['train'] else 4
    assert not (POOL/(k+'.json')).exists() and not (where/'work/p03'/(k+'.issued')).exists()
    cmd=['bash','scripts/p03/launch.sh',k,'2',str(ram),str(gpu),'2',t['module'],*t['args']]
    row.update(state='submitted',submitted=time.time(),command=cmd)
    put(STORE/'status.json',state)
    proc=sp.Popen(cmd,cwd=where,env=dict(os.environ,CODEX_HOOK='0',P03_SHA=t['rev']))
    row['owner']=proc.pid
    print(k,proc.pid,flush=True)
    return proc
def serve():
    assert os.getenv('TMUX') and os.environ['CODEX_HOOK']=='0'
    graph()
    for rev in (E08,E09,EVAL,head()):
        assert sp.check_output(['git','rev-parse','HEAD'],cwd=root(rev),text=True).strip()==rev
    assert sha(root(E09)/'scripts/p03/cmd_common.py')==sha(root(EVAL)/'scripts/p03/cmd_common.py')
    statefile=STORE/'status.json';planfile=STORE/'plan.json'
    if planfile.exists():assert read(planfile)==TASKS
    else:put(planfile,TASKS)
    state=read(statefile) if statefile.exists() else dict(source=head(),plan_sha=sha(planfile),
        started=time.time(),planned=62,throughput=throughput(),rows={k:dict(state='pending') for k in TASKS},**FLAGS)
    assert state['source']==head() and state['plan_sha']==sha(planfile)
    rows=state['rows'];procs={}
    while True:
        for k,t in TASKS.items():
            r=rows[k]
            if r['state'] in END:continue
            try:
                if k in procs:procs[k].poll()
                observe(k,r)
                if t['existing'] and r['state']=='pending':raise ValueError('pilot ticket missing')
                if r['state']=='submitted' and (k not in procs or procs[k].poll() is not None):
                    raise ValueError('uncertain issue')
            except Exception as ex:r.update(state='reconcile',reason=str(ex))
        busy=[k for k,v in rows.items() if v['state'] in ('running','waiting','submitted')]
        cap=state['throughput']['shared_streams']
        # Mature controls and assessments have priority over new training.
        for k,t in sorted(TASKS.items(),key=lambda x:x[1]['train']):
            r=rows[k]
            if r['state']!='pending':continue
            try:
                if k=='P03-dev-rigid-comparison':
                    if not all(v['state'] in END for j,v in rows.items() if j!=k):continue
                if t['depends']:
                    d=t['depends']
                    if not checkpoint(d,t['step']):
                        if rows[d]['state'] in END:r.update(state='blocked',reason='missing checkpoint')
                        continue
                    if any(not TASKS[j]['train'] for j in busy):continue
                    if len(busy)>=max(2,cap):continue
                elif t['train']:
                    if len(busy)>=cap:continue
                    if t['module']=='p03.cmd_train':
                        pilot='P03-dev-E09pilot-recover-7324'
                        ev='P03-dev-E09eval-recover-7324-24'
                        if read(POOL/(pilot+'.json'))['state']!='ended':continue
                        if not (POOL/(ev+'.json')).exists():
                            if sp.call(['tmux','-L','p03dev','has-session','-t','=E09eval-r2'],stderr=sp.DEVNULL)==0:continue
                            r.update(state='blocked',reason='engineering evaluator ticket missing');continue
                        if read(POOL/(ev+'.json'))['state']!='ended':continue
                        prev=root(E09)/'work/p03'
                        if any(read(POOL/(z+'.json'))['exit_code'] for z in (pilot,ev)):
                            r.update(state='blocked',reason='engineering pilot execution interruption');continue
                        a=read(prev/pilot/'receipt.json');b=read(prev/ev/'summary.json')
                        assert a['update']==24 and a['optimizer_steps']==768 and b['requested']==768
                        assert b['checkpoint']==a['checkpoint']['sha256']==sha(prev/pilot/a['checkpoint']['name'])
                        assert all(b['panels'][panel]['artifact_sha256']==sha(prev/ev/(panel+'.npz')) for panel in ('legacy','commands'))
                        state['pilot']=dict(training=pilot,assessment=ev,at=24,artifact=b['checkpoint'],
                                            prior_interruption='7320 incomplete checkpoint ledger; no reuse')
                procs[k]=launch(k,r,state)
                busy.append(k)
            except Exception as ex:r.update(state='reconcile',reason=str(ex))
        state.update(at=time.time(),done=sum(r['state']=='done' for r in rows.values()),
          issued=sum('ticket' in r for r in rows.values()),pending=sum(r['state']=='pending' for r in rows.values()),
          issues=[k for k,r in rows.items() if r['state']=='reconcile'],blocked=[k for k,r in rows.items() if r['state']=='blocked'])
        put(statefile,state)
        if all(v['state'] in END for v in rows.values()):
            put(STORE/'summary.json',dict(state,ended=time.time()));return
        time.sleep(15)
if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='early':early(sys.argv[2],int(sys.argv[3]))
    else:
        STORE.mkdir(exist_ok=True,parents=True)
        with (STORE/'lock').open('a') as l:
            fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
            serve()
