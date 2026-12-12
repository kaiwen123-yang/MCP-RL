"""Finite E12 and native review DAG. No physical retry, time limit or new pool."""
from p02x.resident import read, put, head, ROOT, POOL, FLAGS
from p02x.ladder import sha
import os,time,sys,subprocess as sp,fcntl
from pathlib import Path
OUT=ROOT/'work/p04'
REV=head()
JOBS=POOL/'jobs'
PREFIX='P04-dev-'
ARMS=('keep_raw','drop_raw','keep_avg','drop_avg')
SEEDS=(7321,7422,7523)
PANELS=('now','lag30','straight')
def plan():
    d={}
    def add(label,module,args,ram=5,gpu=0,deps=(),old=False,dest=None):
        k=PREFIX+label
        assert k not in d
        d[k]=dict(module='p04.'+module,args=list(map(str,args)),ram=ram,gpu=gpu,needs=[PREFIX+x for x in deps],
                  external=old,dest=dest or k)
        return label
    for group,rev in [('P1','e6b0bda33554'),('P3','f0e0a60dbb8b')]:
        jobs=[add(f'{group}-{i:02d}','native_'+group.lower(),[i],old=True,dest=f'{group}/parent-{i:02d}') for i in range(8)]
        path=ROOT.parent/('MCP-RL-p04-'+rev)/'work/p04'/group
        add(group+'-review','native_review',[group,path,PREFIX+group+'-review'],3,deps=jobs)
    gates=[]
    for seed in SEEDS:
        extra=[] if seed==7321 else [gates[0]]
        scores=[]
        for arm in ARMS:
            start='E12-'+arm+'-'+str(seed)
            old=seed==7321 and arm in ('drop_raw','keep_avg')
            reuse=seed==7321 and arm=='keep_raw'
            if not reuse:add(start,'e12_train',[arm,seed],6,23376,extra,old)
            for p in PANELS:
                suffix=arm+'-'+str(seed)+'-'+p
                tag=add('E12eval-'+suffix,'e12_eval',[arm,seed,p],5,16000,[] if reuse else [start],reuse and p!='straight')
                scores.append(add('E12score-'+suffix,'e12_score',[arm,seed,p],5,0,[tag],reuse and p=='now'))
        gates.append(add(f'E12compare-{seed}','e12_compare',[seed],3,deps=scores))
    add('E12seeds','e12_seeds',[],4,deps=gates)
    return d
def state(k,s,r):
    f=JOBS/(k+'.json')
    if not f.exists():return
    t=read(f)
    root=Path(t['runtime'])
    cmd=t['command'][1:]
    if t['job']!=k or cmd!=['-B','-u','-m',s['module'],*s['args']]:raise RuntimeError('ticket binding')
    if not s['external'] and root!=ROOT:raise RuntimeError('unexpected owner')
    path=root/'work/p04'/s['dest']
    r.update(state=t['state'],pid=t.get('pid'),runtime=str(root),output=str(path))
    if t['state']=='ended':
        if t['exit_code']!=0:raise RuntimeError('lease exit '+str(t['exit_code']))
        rec=next(x for x in (path/'summary.json',path/'receipt.json',path/'result.json') if x.exists())
        data=read(rec)
        if s['module']=='p04.e12_train':
            if not (data['training_complete'] and data['update']==512 and data['optimizer_steps']==16384 and
                    data['policy_decisions']==8388608 and data['physics_steps']==838860800 and
                    sha(path/'update-000512.pt')==data['checkpoint']['sha256']):raise RuntimeError('budget or checkpoint')
        if data.get('ok') is False or data.get('id',k)!=k:raise RuntimeError('identity or status')
        r.update(state='done',receipt=str(rec),sha256=sha(rec),lease_sha=sha(f))
    elif not Path('/proc',str(t['owner_pid'])).exists():raise RuntimeError('owner missing')
    else:
        for x in [path/'live.json',path/'status.json']:
            if x.exists():
                d=read(x);r.update({a:d[a] for a in ('active','update','policy_decisions','successes','first_warning') if a in d})
                if d.get('rows'):r['closed']=len(d['rows'])
def main():
    assert os.environ.get('TMUX') and os.environ.get('CODEX_HOOK')=='0' and ROOT.name.endswith(REV[:12])
    place=OUT/'continuation';place.mkdir(exist_ok=True)
    lock=(place/'writer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    graph=plan()
    p=place/'plan.json';out=place/'status.json'
    if not p.exists():put(p,graph)
    assert read(p)==graph
    doc=read(out) if out.exists() else dict(source=REV,plan_sha=sha(p),rows={k:dict(state='pending') for k in graph},**FLAGS)
    assert doc['source']==REV and doc['plan_sha']==sha(p)
    rows=doc['rows'];launched={};terminal=('done','blocked','reconcile')
    while True:
        for k,s in graph.items():
            r=rows[k]
            if r['state'] in terminal:continue
            try:
                state(k,s,r)
                if s['external'] and r['state']=='pending':raise RuntimeError('missing prior lease')
                if r['state']=='submitted' and (k not in launched or launched[k].poll()!=None):
                    raise RuntimeError('launch needs review')
            except Exception as e:r.update(state='reconcile',error=repr(e))
        for proc in launched.values():proc.poll()
        busy=[k for k,r in rows.items() if r['state'] in ('waiting','running','submitted')]
        train=sum(graph[k]['gpu']==23376 for k in busy)
        ev=sum(graph[k]['gpu']==16000 for k in busy)
        cpu=sum(not graph[k]['gpu'] and not graph[k]['external'] for k in busy)
        for k,s in graph.items():
            r=rows[k]
            if r['state']!='pending':continue
            dep=[rows[x] for x in s['needs']]
            if any(a['state'] in ('blocked','reconcile') for a in dep):
                r.update(state='blocked',reason='dependency');continue
            if not all(a['state']=='done' for a in dep):continue
            if s['module']=='p04.e12_train' and s['args'][1]!='7321':
                gate=read(Path(dep[0]['receipt']))
                if not (gate['ok'] and gate['expand_seeds'] is True and gate['next_seeds']==[7422,7523]):
                    r.update(state='blocked',reason='no prespecified behavior separation');continue
            if (place/'HOLD').exists():continue
            gpu=s['gpu']
            if (gpu==23376 and train>=2) or (gpu==16000 and ev) or (not gpu and cpu>=2):continue
            if (JOBS/(k+'.json')).exists() or (OUT/(k+'.issued')).exists():
                r.update(state='reconcile',reason='identity occupied');continue
            cmd=['bash','scripts/p04/launch.sh',k,'2' if gpu==23376 else '1',str(s['ram']),str(gpu),'2',s['module'],*s['args']]
            r.update(state='submitted',at=time.time())
            put(out,doc)
            launched[k]=sp.Popen(cmd,cwd=ROOT,env=dict(os.environ,P04_SHA=REV,CODEX_HOOK='0'))
            print(k,launched[k].pid,flush=True)
            train+=gpu==23376;ev+=gpu==16000;cpu+=not gpu
        doc.update(updated=time.time(),done=sum(r['state']=='done' for r in rows.values()),
                   issues={k:r for k,r in rows.items() if r['state']=='reconcile'},hold=(place/'HOLD').exists())
        put(out,doc)
        if all(r['state'] in terminal for r in rows.values()):break
        time.sleep(12)
if __name__=='__main__':main()
