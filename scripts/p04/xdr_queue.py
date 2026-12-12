"""Single-owner XDR CPU queue. Finish the first matched parent before widening.
Identity and engineering checks control admission. The performance score never does.
"""
from pathlib import Path
import fcntl,hashlib,json,math,os,shutil,subprocess as sp,time
from p02x.resident import head,ROOT,read,put,POOL,FLAGS
from p02x.ladder import sha

REV=head()
OUT=ROOT/'work/p04'
DEST=OUT/'xdr'
J=POOL/'jobs'
MODULE='p04.xdr_world'
WIDTH=6
BATCH=24
TOTAL=72
MIN_FREE=96*1024**3
def name(i):return f'P04-dev-XDR-{i:02d}'
def check(x,why):
    if not x:raise ValueError(why)

def observe(i,r,proc):
    k=name(i);f=J/(k+'.json');folder=OUT/k
    if not f.is_file():
        if r['state']=='submitted' and proc is not None and proc.poll() is None:return
        check(r['state']=='pending' and not (OUT/(k+'.issued')).exists(),'uncertain identity')
        return
    t=read(f)
    check(t['runtime']==str(ROOT) and t['job']==k and t['command'][1:]==['-B','-u','-m',MODULE,f'{i:02d}']
          and (OUT/(k+'.issued')).read_text().strip()==REV,'worker identity')
    r.update(state=t['state'],pid=t.get('pid'),started=t.get('started'))
    if (folder/'status.json').exists():
        z=read(folder/'status.json')
        r.update(active=z.get('active'),closed=len(z.get('rows',{})),status=z['status'])
    if t['state']!='ended':
        check(Path('/proc',str(t['owner_pid'])).exists(),'missing lease owner')
        return
    check(t['exit_code']==0,'worker exit '+str(t['exit_code']))
    res=folder/'result.json';v=read(res)
    check(v['id']==k and v['planned']==4 and len(v['rows'])<=4 and v['spec']['parent']==i,'denominator drift')
    r.update(state='done',active=None,status=v['status'],closed=len(v['rows']),
             successes=v.get('successes',0),sha256=sha(res),lease_sha=sha(f),ended=t['ended'])
    for key in ('entry_qualified','physical_effect_verified','prefix_verified','pair_verified','failure_class','blocked'):
        r[key]=v.get(key)
    check(v.get('blocked') is False,'inspect '+str(v.get('failure_class') or v.get('status')))
    # Short and long stopping are separate tests and can give different outcomes.
    def every(x):return bool(x) and (not isinstance(x,dict) or all(x.values()))
    expected={c+'-'+a for c in ('short_brake','hidden_hold') for a in ('ppo_pd9_prep','ppo_student_prep')}
    r['witness']=bool(set(v['rows'])==expected and v['entry_qualified'] and every(v['physical_effect_verified']) and
        every(v['prefix_verified']) and every(v['pair_verified']) and v.get('verified_branches')==4 and all(y.get('completed') and y.get('policy_force_verified') and
        y.get('changed_force_inputs') and y.get('transfer',{}).get('nonzero_applied') and
        y.get('hard') and y['hard']['bad_ticks']==0 and y['hard']['samples']==y.get('ticks') and
        not y.get('unbound_lift_ticks') and not y.get('hold_violation') and
        math.isfinite(y['hard']['max_native_tolerance_fraction']) and
        y.get('input_margin_rad',-1)>=0 for y in v['rows'].values()))

def run():
    check(os.environ.get('TMUX') and os.environ.get('CODEX_HOOK')=='0' and ROOT.name=='MCP-RL-p04-'+REV[:12],'frozen tmux')
    DEST.mkdir(exist_ok=True)
    owner=(POOL/'p04-xdr.lock').open('a')
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=[Path(__file__).with_name('xdr_'+x+'.py') for x in ('plan','world','queue','verify')]
    ids=[name(i) for i in range(TOTAL)]
    plan=dict(source=REV,sources={f.name:sha(f) for f in files},jobs=ids,parents=TOTAL,planned=TOTAL*4,
              resources=[1,5,0,8],width=WIDTH,batch=BATCH,pilot=ids[0],stage='CPU paired closed loop',
              control='frozen PPO-6201 with PD9 or student-7651 under per-swing permission',
              release_after_ticks=[250,750],no_replacement=True,**FLAGS)
    from p04.xdr_plan import generate
    panel=json.loads(json.dumps(generate(),allow_nan=False))
    encoded=json.dumps(panel,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()
    check(hashlib.sha256(encoded).hexdigest()=='0e827a2e016b8b986bcf726781c78a547d5872d96adfc468668c8ec1d7e29d82','registered input hash')
    check(len(panel['parents'])==TOTAL and [v['id'] for v in panel['parents']]==ids,'roster identity')
    f=DEST/'domains.json'
    if not f.exists():put(f,panel)
    check(read(f)==panel,'physical draws changed')
    plan['domain_sha256']=sha(f)
    reg=DEST/'plan.json';path=DEST/'status.json'
    if not reg.is_file():put(reg,plan)
    check(read(reg)==plan,'plan drift')
    d=read(path) if path.is_file() else dict(source=REV,plan_sha=sha(reg),rows={k:dict(state='pending') for k in ids},**FLAGS)
    check(d['source']==REV and d['plan_sha']==sha(reg) and set(d['rows'])==set(ids),'state drift')
    rows=d['rows'];procs={}
    while True:
        for p in procs.values():p.poll()
        for i,k in enumerate(ids):
            row=rows[k]
            if row['state'] in ('done','reconcile'):continue
            if row['state']=='pending' and not (J/(k+'.json')).exists() and not (OUT/(k+'.issued')).exists():continue
            try:observe(i,row,procs.get(i))
            except Exception as e:row.update(state='reconcile',reason=repr(e))
        busy=sum(r['state'] in ('waiting','running','submitted') for r in rows.values())
        issues=[k for k,r in rows.items() if r['state']=='reconcile']
        done=sum(r['state']=='done' for r in rows.values())
        witness=[k for k,r in rows.items() if r.get('witness')]
        if not witness and done>=4:issues.append('no verified exposure in first four registered parents')
        # An ineligible start remains in the denominator. Only the original first
        # four IDs may be attempted serially if a calibration witness is absent.
        limit=min(TOTAL,(done//BATCH+1)*BATCH) if witness else min(4,done+1)
        free=shutil.disk_usage(OUT).free
        hold=(DEST/'HOLD').exists() or free<MIN_FREE
        if not issues and not hold:
            for i,k in enumerate(ids[:limit]):
                if busy>=WIDTH:break
                r=rows[k]
                if r['state']!='pending':continue
                check(not (J/(k+'.json')).exists() and not (OUT/k).exists() and
                      not list(ROOT.parent.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'occupied identity '+k)
                args=['bash','scripts/p04/launch.sh',k,*map(str,plan['resources']),MODULE,f'{i:02d}']
                r.update(state='submitted',submitted=time.time());put(path,d)
                procs[i]=sp.Popen(args,cwd=ROOT,env=dict(os.environ,CODEX_HOOK='0',P04_SHA=REV,CUDA_VISIBLE_DEVICES=''))
                print(k,procs[i].pid,flush=True);busy+=1
        d.update(updated=time.time(),free_gib=round(free/2**30,2),hold=hold,active=busy,done=done,
                 issues=issues,calibration=witness[:1],opened_through=limit-1,
                 closed=sum(r.get('closed',0) for r in rows.values()),planned=TOTAL*4)
        if done==TOTAL or (issues and busy==0):
            put(path,dict(d,finished=time.time(),outcome='complete' if done==TOTAL else 'inspect'))
            print('XDR',done,issues,flush=True)
            return
        put(path,d);time.sleep(8)

if __name__=='__main__':run()
