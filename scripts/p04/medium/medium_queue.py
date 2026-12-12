"""MF65 finite, dependency-driven tmux queue. No time cutoff, no training retries."""
import os,sys,time,subprocess as sp,fcntl
from pathlib import Path
from p02x.resident import POOL,ROOT,read,put,head,FLAGS
from p02x.ladder import sha
J=POOL/'jobs'
OUT=ROOT/'work/p04'
HERE=OUT/'mf-queue'
REV=head()
MOD='p04.medium.medium_train'
CACHE=ROOT.parent/'MCP-RL-p04-e6b0bda33554/work/p04/P04-dev-force-prepare/cache'
PIN='ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'
SEEDS=(7651,7652,7653)
def key(m,s):return f'P04-dev-MF-{m}-{s}'
def check(q,t):
    if not q:raise ValueError(t)
def plan():
    out={}
    for seed in SEEDS:
        for m in ('teacher','student','distill'):
            k=key(m,seed)
            after=[] if m!='distill' else [key(a,seed)for a in ('student','teacher')]
            out[k]=dict(method=m,seed=seed,args=[m,str(seed)],after=after,module=MOD,cores=2,ram_gib=6,
                gpu_mib=32768 if m=='teacher' else 16384,scratch_gib=2,updates=4096,batch=2048,manifest=PIN)
    return out
def observe(k,s,row,proc):
    path=J/(k+'.json');d=OUT/k
    if not path.exists():
        if row['state']=='submitted' and proc and proc.poll() is None:return
        check(row['state']=='pending' and not (OUT/(k+'.issued')).exists(),'orphan dispatch marker')
        return
    w=read(path)
    check(w['job']==k and w['runtime']==str(ROOT) and (OUT/(k+'.issued')).read_text().strip()==REV
          and w['command'][1:]==['-B','-u','-m',MOD,*s['args']],'lease identity')
    row.update(state=w['state'],pid=w.get('pid'),started=w.get('started'))
    if (d/'live.json').exists():
        v=read(d/'live.json')
        check(v['id']==k and v['source']==REV and v['sampled']==2048*v['step'] and v['step']==v['optimizer_steps'],'counter identity')
        row.update({a:v[a]for a in ('step','sampled','loss','samples_s','elapsed_s','peak_allocated_mib','peak_reserved_mib')})
    if w['state']!='ended':
        check(Path('/proc',str(w['owner_pid'])).is_dir(),'missing lease owner')
        return
    check(w['exit_code']==0,'worker exited '+str(w['exit_code']))
    r=read(d/'receipt.json')
    check(r['id']==k and r['source']==REV and r['manifest']==PIN and r['ok'] and r['training_complete']
          and r['evaluation_complete'] and r['optimizer_steps']==4096 and r['batch']==2048 and
          r['windows']==8388608 and r['initial_sha256']!=r['final_parameters'] and r['roundtrip'],'completion')
    check(all((d/p).is_file() and sha(d/p)==digest for p,digest in r['files'].items()),'changed output')
    row.update(state='done',receipt_sha=sha(d/'receipt.json'),sampling=r['sample_sha256'],
               checkpoint=r['checkpoint'],parameters=r['parameters'],completed=r['completed'],initial=r['initial_sha256'])
def main():
    check(os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0' and ROOT.name.endswith(REV[:12]),'frozen tmux')
    check(sha(CACHE/'manifest.json')==PIN,'original data')
    preparation=read(J/'P04-dev-force-prepare.json')
    check(preparation['state']=='ended' and preparation['exit_code']==0,'prepare lease')
    HERE.mkdir(exist_ok=True);guard=(HERE/'lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=plan();spec=HERE/'plan.json';f=HERE/'status.json'
    if not spec.exists():put(spec,jobs)
    check(read(spec)==jobs,'roster changed')
    d=read(f) if f.exists() else dict(source=REV,plan_sha=sha(spec),order=list(jobs),
        rows={k:dict(state='pending')for k in jobs},started=time.time(),**FLAGS)
    check(d['source']==REV and d['plan_sha']==sha(spec),'frozen source')
    rows=d['rows'];procs={}
    while True:
        for proc in procs.values():proc.poll()
        for k,s in jobs.items():
            r=rows[k]
            if r['state'] in ('done','reconcile','blocked'):continue
            try:observe(k,s,r,procs.get(k))
            except Exception as e:r.update(state='reconcile',error=repr(e))
        for k,s in jobs.items():
            if rows[k]['state']=='pending' and any(rows[a]['state'] in ('reconcile','blocked') for a in s['after']):
                rows[k].update(state='blocked',reason='failed prerequisite; retain original source')
        issues={k:v.get('error')for k,v in rows.items() if v['state']=='reconcile'}
        for seed in SEEDS:
            done=[r for k,r in rows.items() if k.endswith(str(seed)) and r['state']=='done']
            if len(set(x['sampling'] for x in done))>1:issues[str(seed)]='sample drift'
        width=3
        if (HERE/'width').exists():
            value=(HERE/'width').read_text().strip()
            if value in ('1','2','3','4'):width=int(value)
        busy=[k for k,v in rows.items() if v['state']in ('submitted','waiting','running')]
        held=(HERE/'HOLD').exists()
        for k,s in jobs.items():
            if held or len(busy)>=width:break
            if rows[k]['state']!='pending' or not all(rows[a]['state']=='done' for a in s['after']):continue
            if s['method']=='teacher' and sum(jobs[a]['method']=='teacher'for a in busy)>=2:continue
            if any(jobs[a]['method']==s['method'] for a in issues if a in jobs):
                rows[k].update(state='blocked',reason='unresolved same-method failure');continue
            if str(s['seed']) in issues:
                rows[k].update(state='blocked',reason='unpaired sample');continue
            check(not (OUT/k).exists() and not (OUT/(k+'.issued')).exists()and not (J/(k+'.json')).exists(),'duplicate')
            cmd=['bash','scripts/p04/launch.sh',k,'2','6',str(s['gpu_mib']),'2',MOD,*s['args']]
            rows[k].update(state='submitted',submitted=time.time());put(f,d)
            procs[k]=sp.Popen(cmd,cwd=ROOT,env=dict(os.environ,CODEX_HOOK='0',P04_SHA=REV))
            print(k,procs[k].pid,flush=True);busy.append(k)
        d.update(updated=time.time(),done=sum(r['state']=='done'for r in rows.values()),width=width,active=len(busy),
            hold=held,issues=issues,sampled=sum(r.get('sampled',0)for r in rows.values()))
        if not busy and (not any(v['state']=='pending' for v in rows.values()) or (issues and not held)):
            put(f,dict(d,finished=time.time()));return
        put(f,d);time.sleep(5)
if __name__=='__main__':main()

