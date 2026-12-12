"""Single entry for the registered P04 joint simulation and its offline audit.

python -B scripts/p04/closed_loop.py plan       # local, no dependencies
python -B scripts/p04/closed_loop.py status     # local snapshot or live D57
python -B scripts/p04/closed_loop.py run        # in a frozen D57 runtime
python -B scripts/p04/closed_loop.py audit      # live, read-only ledger checks
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess as sp,sys,time,shlex
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/p04/closed_loop.json'
BASE=Path('/root/autodl-tmp')
JOBS=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
DEST=ROOT/'work/p04/joint'
OUT=ROOT/'results/terrain_memory/p04'
PREFIX='P04-dev-'
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def ensure(q,reason):
    if not q:raise ValueError(reason)
def save(path,row):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(row,indent=1,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)
def recipe():
    c=read(CONFIG)
    ensure(c['version']=='P04-joint-1' and c['parents']==[0,2,5,7] and c['base_parents']==[0,5],'parent scope')
    ensure(c['estimation']['seed']==7651 and c['policy']['seed']==6201 and
        c['policy']['normal_force_features']==[63,66,69,72] and c['control']['keep_native_contact_checks']
        and not c['data']['real_hardware'] and not c['control']['latency_is_gate'],'execution scope')
    return c
def graph(c):
    result={}
    def item(key,mod,args,requires=(),training=None,gate=None):
        k=PREFIX+key
        ensure(k not in result,'duplicate graph key')
        result[k]=dict(module='p04.'+mod,args=list(map(str,args)),requires=list(requires),training=training,
            gate=gate,cores=1,ram_gib=5 if mod in ('closed_joint','closed_variant') else 4,
            scratch_gib=6 if mod=='closed_joint' else 5 if mod=='closed_native' and args[0]=='transfer' else 4)
        return k
    student=PREFIX+'MF-student-7651';short=PREFIX+'FT-temporal9-7651'
    for i in c['parents']:
        dependencies=[]
        if i in c['base_parents']:
            root=item(f'CLshadowR-{i:02d}','closed_native',['shadow',i],training=student)
            prep=item(f'CLtransferR-{i:02d}','closed_native',['transfer',i],[root],student)
            t9=item(f'CLshadowR-T9-{i:02d}','closed_native',['shadow',i,'temporal9'],[root],short)
            item(f'CLclosedR-{i:02d}','closed_native',['closed',i],[root],student,root)
            item(f'CLclosedR-T9-{i:02d}','closed_native',['closed',i,'temporal9'],[t9],short,t9)
            item(f'CLmpcR-{i:02d}','closed_mpc',[i],[root],student)
            dependencies=[root,prep]
        main=item(f'CLjoint-{i:02d}','closed_joint',[i],dependencies,student)
        if i==0:
            for method in c['estimation']['frozen_variants']:
                ensure(method in ('temporal9','teacher','distill'),'unknown model')
                training=short if method=='temporal9' else PREFIX+'MF-'+method+'-7651'
                item('CLvariant-'+method+'-7651','closed_variant',[method,7651],[root,t9] if method=='temporal9' else [root],training)
    return result
def local_status():
    s=read(OUT/'snapshot.json')
    return dict(as_of=s['at'],rows={k:v for k,v in s['rows'].items() if k.startswith('CL')})
def inspect(k,s):
    f=JOBS/(k+'.json')
    if not f.exists():return dict(state='pending')
    t=read(f)
    location=Path(t['runtime']);d=location/'work/p04'/k
    cmd=['-B','-u','-m',s['module'],*s['args']]
    ensure(t['job']==k and t['command'][1:]==cmd and location.parent==BASE and
           location.name=='MCP-RL-p04-'+(d.parent/(k+'.issued')).read_text().strip()[:12],'ticket or source mismatch '+k)
    r=dict(state=t['state'],pid=t.get('pid'),directory=str(d),started=t.get('started'))
    if t['state']!='ended':
        ensure(Path('/proc',str(t['owner_pid'])).is_dir(),'missing lease owner '+k)
        if (d/'status.json').exists():
            q=read(d/'status.json');r.update(active=q.get('active'),branches=len(q['rows']))
        return r
    rec=d/'result.json'
    ensure(t['exit_code']==0 and rec.is_file(),'missing result or failed ticket '+k)
    q=read(rec)
    ensure(q['id']==k,'result ID '+k)
    r.update(state='done',status=q['status'],branches=len(q['rows']),planned=q['planned'],successes=q['successes'],
             sha256=sha(rec),lease_sha=sha(f))
    if k.startswith(PREFIX+'CLshadowR'):
        z=q['rows'].get('short_brake-shadow',{})
        r.update(would_veto=z.get('would_veto'),parity=q.get('checks',{}).get('short_brake-shadow',{}).get('passed',False))
    return r
def measure(plan):
    d={}
    for k,s in plan.items():
        try:d[k]=inspect(k,s)
        except Exception as e:d[k]=dict(state='reconcile',reason=str(e))
    return d
def allow(s,rows):
    for dep in s['requires']:
        z=rows[dep]
        if z['state'] in ('blocked','reconcile'):return 'blocked','dependency '+dep
        if z['state']!='done':return 'pending','waiting for '+dep
        if z['status']!='complete' or not z.get('parity',True):return 'blocked','unverified parent or shadow '+dep
    if s['gate'] and not rows[s['gate']].get('would_veto'):
        return 'skipped','shadow found no possible extra veto'
    f=JOBS/(s['training']+'.json')
    if not f.exists():
        mf=BASE/'MCP-RL-p04-76a3a91cf84f/work/p04/mf-queue/status.json'
        if mf.exists() and read(mf)['rows'].get(s['training'],{}).get('state') in ('pending','submitted'):
            return 'pending','waiting for registered training'
        return 'blocked','weight not registered'
    t=read(f)
    if t['state']!='ended':
        if not Path('/proc',str(t['owner_pid'])).is_dir():return 'blocked','training owner missing'
        return 'pending','waiting for final checkpoint'
    if t.get('exit_code')!=0:return 'blocked','trainer failed'
    rec=read(Path(t['runtime'])/'work/p04'/s['training']/'receipt.json')
    if rec.get('ok') and rec.get('roundtrip') and rec.get('evaluation_complete') and rec.get('manifest')==recipe()['data']['manifest_sha256']:
        return 'eligible',None
    return 'blocked','unverified checkpoint'
def run_loop():
    import fcntl
    ensure(os.environ.get('TMUX') and os.environ.get('CODEX_HOOK')=='0' and ROOT.parent==BASE,'frozen D57 only')
    rev=sp.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    ensure(ROOT.name=='MCP-RL-p04-'+rev[:12],'source pin')
    c=recipe();g=graph(c)
    from p04 import closed_native as cn,closed_transfer as ct,closed_joint as cj
    ensure((cn.METHOD,cn.RISK,ct.GAIN,ct.CAP_BW)==tuple(c['control'][k] for k in
           ('interlock','risk_fraction','transfer_gain','pair_cap_bodyweight')),'safety or feedback changes need a new identity')
    ensure(c['clock']['blocked_ticks']==cn.p.design(0)['cards'][cn.CARD]
           and c['clock']['after_ticks']==cn.p.design(0)['after_ticks']
           and c['clock']['control_hz']*cn.DT==1 and c['clock']['plant_hz']*cn.PHYS==1,
           'clock mismatch')
    ensure((ROOT/c['policy']['b0']).is_file() and cn.MODEL_SEED==c['estimation']['seed'],'policy configuration')
    DEST.mkdir(parents=True,exist_ok=True)
    handle=(JOBS.parent/'p04-closed-authority.lock').open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=dict(source=rev,contract=c,config_sha=sha(CONFIG),tasks=g)
    if not (DEST/'plan.json').exists():save(DEST/'plan.json',spec)
    ensure(read(DEST/'plan.json')==spec,'plan drift')
    children={};held=DEST/'HOLD'
    while True:
        rows=measure(g)
        for k,p in children.items():
            if p.poll() is None and rows[k]['state']=='pending':rows[k]['state']='submitted'
            elif p.poll()!=None and rows[k]['state']=='pending':rows[k].update(state='reconcile',reason='launch failed')
        active=sum(z['state'] in ('submitted','running','waiting') for z in rows.values())
        for k,s in g.items():
            z=rows[k]
            if z['state']!='pending':continue
            state,why=allow(s,rows)
            if state!='eligible':z.update(state=state,reason=why);continue
            if held.exists() or active>=c['parallel_parents']:continue
            ensure(not list(BASE.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')) and not (JOBS/(k+'.json')).exists(),'orphan issuance or duplicate '+k)
            args=['bash','scripts/p04/launch.sh',k,str(s['cores']),str(s['ram_gib']),'0',str(s['scratch_gib']),s['module'],*s['args']]
            children[k]=sp.Popen(args,cwd=ROOT,env=dict(os.environ,CODEX_HOOK='0',P04_SHA=rev))
            z.update(state='submitted',owner_pid=children[k].pid);active+=1
            print(k,children[k].pid,flush=True)
        complete=all(z['state'] in ('done','skipped','reconcile','blocked') for z in rows.values())
        save(DEST/'status.json',dict(rows=rows,updated=time.time(),complete=complete,source=rev,
            hold=held.exists(),deadline=None,issues=[k for k,z in rows.items() if z['state'] in ('reconcile','blocked')]))
        if complete:break
        time.sleep(10)
def permit():
    # Extension to the same launcher, retaining the earlier immutable parent and veto histories.
    import fcntl
    rev=sp.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    ensure(ROOT.parent==BASE and JOBS.exists() and ROOT.name=='MCP-RL-p04-'+rev[:12],'frozen D57 only')
    k=PREFIX+'CLpermit-05'
    lock=(JOBS.parent/'p04-permit05-authority.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    live=JOBS/(k+'.json')
    if live.exists():
        t=read(live)
        ensure(t['command'][1:]==['-B','-u','-m','p04.closed_permission','5'],'permit identity')
        print(k,t['runtime'],t['state']);return
    ensure(not list(BASE.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'uncertain permit dispatch')
    g=graph(recipe())
    for dep in (PREFIX+'CLshadowR-05',PREFIX+'CLclosedR-05'):
        r=inspect(dep,g[dep])
        ensure(r['state']=='done' and r['status']=='complete' and r.get('parity',True),'requires verified '+dep)
    cmd=f'export CODEX_HOOK=0 P04_SHA={rev}; bash scripts/p04/launch.sh {k} 1 5 0 6 p04.closed_permission 5 >>work/p04/{k}.launch 2>&1'
    sp.run(['tmux','new-session','-d','-s','p04-permit-05','-c',str(ROOT),cmd],check=True)
    print(k,'submitted',rev)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('action',choices=('plan','status','run','audit','permit','domains','domain-audit','serve'),nargs='?',default='status')
    action=a.parse_args().action
    c=recipe();g=graph(c)
    if action=='plan':result=dict(contract=c,jobs=g)
    elif action=='status':
        result=(read(DEST/'status.json') if (DEST/'status.json').exists() else dict(rows=measure(g))) if JOBS.exists() else local_status()
    elif action=='audit':
        if not JOBS.exists():
            path=OUT/'joint/audit.json'
            ensure(path.is_file(),'run audit in D57 or read an archived audit')
            result=read(path)
        else:
            return sp.run(['bash','-c','source scripts/autodl_d57_env.sh && export CODEX_HOOK=0 PYTHONPATH="$PWD/scripts:$PYTHONPATH" && python -B -m p04.closed_audit --quick'],cwd=ROOT,check=True)
    elif action=='domain-audit':
        if not JOBS.exists():result=read(OUT/'domains/audit.json')
        else:
            return sp.run(['bash','-c','source scripts/autodl_d57_env.sh && export CODEX_HOOK=0 PYTHONPATH="$PWD/scripts:$PYTHONPATH" && python -B -m p04.closed_domain_audit'],cwd=ROOT,check=True)
    elif action=='domains':
        if not JOBS.exists():result=read(ROOT/'scripts/p04/closed_domains.json')
        else:
            dr=BASE/'MCP-RL-p04-106940d4227a'
            ensure(sha(ROOT/'scripts/p04/closed_domains.json')==sha(dr/'scripts/p04/closed_domains.json'),'different DR study')
            f=dr/'work/p04/domains/status.json'
            if f.exists():result=read(f)
            else:
                cmd='export CODEX_HOOK=0; source scripts/autodl_d57_env.sh && export PYTHONPATH="$PWD/scripts:$PYTHONPATH" && python -B -m p04.domain_queue >> work/p04/dr.log 2>&1'
                sp.run(['tmux','new-session','-d','-s','p04-dr','-c',str(dr),cmd],check=True)
                result=dict(submitted=True,source=dr.name)
    elif action=='permit':return permit()
    elif action=='run':
        ensure(ROOT.parent==BASE and JOBS.is_dir(),'simulation only on the frozen D57 tree with W61')
        if sp.run(['tmux','has-session','-t','=p04-joint'],stderr=sp.DEVNULL).returncode==0:
            print('p04-joint already active');return
        DEST.mkdir(parents=True,exist_ok=True)
        cmd='export CODEX_HOOK=0; source scripts/autodl_d57_env.sh && export PYTHONPATH="$PWD/scripts:$PYTHONPATH" && python -B -m p04.closed_loop serve >> work/p04/joint/queue.log 2>&1'
        sp.run(['tmux','new-session','-d','-s','p04-joint','-c',str(ROOT),cmd],check=True)
        print(DEST);return
    else:return run_loop()
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
