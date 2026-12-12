"""Finite dependency queues. Exact original W61 slots, no wall timeout, terminal failure retained."""
from p05.common import *
import fcntl,time
def plan(line):
    if line in ('fit','test'):
        return [{'id':f'{line}-{a}-{k}','module':'p05.fit' if line=='fit' else 'p05.evaluate',
                 'args':[a,str(k)],'needs':[] if line=='fit' else [f'fit-{a}-{k}'],
                 'resources':[1,4,20992,3] if line=='fit' else [1,3,6300,1]}
                for k in (7661,7662,7663) for a in ('both','base','clock','wide')]
    if line=='cross':
        models=[('free',7651),('ordered',7651)]+[(a,s) for s in (7661,7662,7663)for a in ('both','base','clock','wide')]
        return [dict(id=f'cross-{a}-{s}-{block}',module='p05.cross',args=[a,str(s),str(block)],
            resources=[1,3,4800,1],needs=[]if s==7651 else [f'fit-{a}-{s}'],
            physical=[f'P04-dev-XDR-{i:02d}'for i in range(24*block,24*(block+1))])for block in range(3)for a,s in models]
    return read(HERE/(line+'.json'))
def update(row):
    task=PREFIX+row['id'];lease=POOL/(task+'.json')
    if not lease.exists():return
    rec=read(lease);r=Path(rec['runtime']);out=r/'work/p04'/task
    check(r==ROOT and rec['job']==task and rec['command'][1:]==['-B','-u','-m',row['module'],*row['args']],'ticket drift')
    row['state']=rec['state']
    if (out/'live.json').is_file():row['live']=read(out/'live.json')
    if rec['state']!='ended':return
    if rec['exit_code']!=0:row.update(state='failed',reason=str(rec['exit_code']));return
    path,done=complete(task)
    check(path==out,'receipt path')
    for name,digest in done['files'].items():
        check(sha(out/name)==digest,'changed output '+name)
    row.update(state='done',receipt=sha(out/'receipt.json'))
def main(line):
    rev=revision()
    check(ROOT.name=='MCP-RL-p04-'+rev[:12] and os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0','frozen tmux required')
    directory=W/('X5-'+line)
    directory.mkdir(exist_ok=True)
    lock=(directory/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    planfile=directory/'plan.json';status=directory/'status.json'
    if not planfile.exists():put(planfile,dict(plan=plan(line),source=rev))
    check(read(planfile)==dict(plan=plan(line),source=rev),'plan mismatch')
    doc=read(status) if status.exists()else dict(source=rev,line=line,started=now(),deadline=None,
        rows={r['id']:dict(r,state='pending')for r in plan(line)})
    rows=doc['rows']
    children={}
    while True:
        held=(directory/'HOLD').exists()
        for key,row in rows.items():
            if row['state']in ('done','blocked','failed','reconcile'):continue
            try:
                update(row)
                if row['state']=='issued' and key in children and children[key].poll() is not None:row.update(state='reconcile',reason='launcher returned without lease')
            except Exception as exc:row.update(state='reconcile',reason=repr(exc))
        running=[r for r in rows.values() if r['state']in ('running','waiting','issued','registered','queued')]
        cap={'fit':4,'test':1,'soil':2,'memory':2,'timing':1}.get(line,1)
        if line=='fit':
            # Ramp on first measured training allocation rather than concurrent cold starts.
            if not any(r.get('live',{}).get('step',0)>=4 or r['state']=='done' for r in rows.values()):cap=1
            elif max((r.get('live',{}).get('reserved',0)for r in rows.values()),default=0)>20200:cap=3
        if not held and len(running)<cap:
            for key,row in rows.items():
                if row['state']!='pending':continue
                dep=[POOL/(PREFIX+k+'.json') for k in row['needs']]
                dep.extend(POOL/(j+'.json')for j in row.get('physical',[]))
                if any(f.exists() and read(f)['state']=='ended' and read(f).get('exit_code')!=0 for f in dep):
                    row.update(state='blocked',reason='terminal prerequisite');continue
                if not all(f.exists()and read(f)['state']=='ended' for f in dep):continue
                try:
                    for k in row['needs']:complete(PREFIX+k)
                    for ticket in row.get('physical',[]):
                        v=read(POOL/(ticket+'.json'))
                        check(not read(Path(v['runtime'])/'work/p04'/ticket/'result.json')['blocked'],'blocked physical input')
                    name=PREFIX+key
                    check(not (POOL/(name+'.json')).exists()and not list(BASE.glob('MCP-RL-p04-*/work/p04/'+name+'.issued')),'duplicate ticket')
                    row.update(state='issued',issued=now());put(status,doc)
                    args=['bash','scripts/p04/launch.sh',name,*map(str,row['resources']),row['module'],*row['args']]
                    children[key]=subprocess.Popen(args,cwd=ROOT,env=dict(os.environ,P04_SHA=rev,CODEX_HOOK='0'))
                    print(now(),key,'sent to W61',flush=True)
                except Exception as exc:row.update(state='reconcile',reason=repr(exc))
                break
        for v in children.values():v.poll()
        doc.update(at=now(),done=sum(r['state']=='done' for r in rows.values()),issues={k:r.get('reason')for k,r in rows.items()
             if r['state']in ('failed','blocked','reconcile')},held=held)
        put(status,doc)
        if doc['done']+len(doc['issues'])==len(rows):
            put(status,dict(doc,finished=now()));return
        time.sleep(8)
if __name__=='__main__':main(sys.argv[1])
