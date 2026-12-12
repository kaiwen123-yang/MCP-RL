"""D57 finite FT roster. All twelve train AND score at the registered budget.
Controls at work/p04/ft-queue: HOLD blocks new dispatch. width is 1 or 2.
"""
import os,subprocess as sp,time,fcntl,sys,statistics,hashlib
from pathlib import Path
from p02x.resident import POOL,ROOT,read,put,head,FLAGS
from p02x.ladder import sha
J=POOL/'jobs'
OUT=ROOT/'work/p04'
HERE=OUT/'ft-queue'
REV=head()
CACHED=ROOT.parent/'MCP-RL-p04-e6b0bda33554/work/p04/P04-dev-force-prepare/cache'
PIN='ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'
MOD='p04.transformers.transformer_train'
METHODS=['temporal9','temporal33','leg33','leg33res']
SEEDS=[7651,7652,7653]
def plan():
    out={}
    for seed,order in zip(SEEDS,[[0,1,2,3],[2,3,1,0],[3,0,2,1]]):
        for index in order:
            method=METHODS[index]
            k=f'P04-dev-FT-{method}-{seed}'
            out[k]=dict(module=MOD,args=[method,str(seed)],cores=2,ram_gib=7,gpu_mib=20480,
                        scratch_gib=2,updates=3072,batch=2048,manifest=PIN)
    return out
def check(ok,msg):
    if not ok:raise ValueError(msg)
def observe(k,s,row,proc):
    ticket=J/(k+'.json')
    if not ticket.exists():
        if row['state']=='submitted' and proc and proc.poll() is None:return
        check(row['state']=='pending' and not (OUT/(k+'.issued')).exists(),'uncertain launch')
        return
    t=read(ticket)
    check(t['job']==k and t['runtime']==str(ROOT) and (OUT/(k+'.issued')).read_text().strip()==REV
          and t['command'][1:]==['-B','-u','-m',MOD,*s['args']],'identity')
    d=OUT/k
    row.update(state=t['state'],pid=t.get('pid'),ticket=str(ticket),started=t.get('started'))
    if (d/'live.json').exists():
        live=read(d/'live.json')
        check(live['id']==k and live['source']==REV and live['step']==live['optimizer_steps'] and
              live['sampled']==2048*live['step'],'progress counters')
        row.update({x:live[x] for x in ('step','sampled','loss','samples_s','elapsed_s','peak_allocated_mib','peak_reserved_mib')})
    if t['state']!='ended':
        check(Path('/proc',str(t['owner_pid'])).is_dir(),'missing owner')
        return
    row.update(exit_code=t['exit_code'],lease_sha=sha(ticket))
    check(t['exit_code']==0,'train or evaluation exit '+str(t['exit_code']))
    r=read(d/'receipt.json')
    check(r['ok'] and r['training_complete'] and r['evaluation_complete'] and r['roundtrip']
          and r['id']==k and r['source']==REV and r['manifest']==PIN and
          r['optimizer_steps']==3072 and r['windows']==6291456 and r['batch']==2048
          and r['initial_sha256']!=r['final_parameters'] and len(r['train_parents'])==15,'terminal checks')
    check(all((d/f).is_file() and sha(d/f)==digest for f,digest in r['files'].items()),'artifact mismatch')
    row.update(state='done',receipt=str(d/'receipt.json'),receipt_sha=sha(d/'receipt.json'),
               sampling=r['sample_sha256'],checkpoint=r['checkpoint'],parameters=r['parameters'],completed=r['completed'])
def main():
    check(os.environ.get('TMUX') and os.getenv('CODEX_HOOK')=='0' and ROOT.name.endswith(REV[:12]),'frozen tmux')
    check(sha(CACHED/'manifest.json')==PIN,'cache drift')
    prior=read(J/'P04-dev-force-prepare.json')
    check(prior['state']=='ended' and not prior['exit_code'],'prepare incomplete')
    HERE.mkdir(exist_ok=True)
    lock=(HERE/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=HERE/'plan.json';f=HERE/'status.json'
    jobs=plan()
    if not spec.exists():put(spec,jobs)
    check(read(spec)==jobs and len(jobs)==12,'registration drift')
    d=read(f) if f.exists() else dict(source=REV,plan_sha=sha(spec),order=list(jobs),
         rows={k:dict(state='pending') for k in jobs},started=time.time(),**FLAGS)
    check(d['source']==REV and d['plan_sha']==sha(spec),'revision drift')
    rows=d['rows'];procs={}
    while True:
        for proc in procs.values():proc.poll()
        for k,s in jobs.items():
            r=rows[k]
            if r['state'] in ('done','reconcile'):continue
            try:observe(k,s,r,procs.get(k))
            except Exception as e:r.update(state='reconcile',error=repr(e))
        issues={k:v.get('error') for k,v in rows.items() if v['state']=='reconcile'}
        for seed in SEEDS:
            done=[r for k,r in rows.items() if k.endswith(str(seed)) and r['state']=='done']
            if len(set(r['sampling'] for r in done))>1:issues[str(seed)]='sampling mismatch'
        width=1
        if (HERE/'width').exists():
            value=(HERE/'width').read_text().strip()
            if value in ('1','2'):width=int(value)
        busy=sum(r['state'] in ('submitted','waiting','running') for r in rows.values())
        held=(HERE/'HOLD').exists()
        for k,s in jobs.items():
            if held or issues or busy>=width:break
            if rows[k]['state']!='pending':continue
            check(not (OUT/k).exists() and not (OUT/(k+'.issued')).exists() and not (J/(k+'.json')).exists(),'pre-existing identity')
            cmd=['bash','scripts/p04/launch.sh',k,'2','7','20480','2',MOD,*s['args']]
            rows[k].update(state='submitted',submitted=time.time());put(f,d)
            procs[k]=sp.Popen(cmd,cwd=ROOT,env=dict(os.environ,CODEX_HOOK='0',P04_SHA=REV))
            print(k,procs[k].pid,flush=True);busy+=1
        d.update(updated=time.time(),done=sum(r['state']=='done' for r in rows.values()),width=width,
            active=busy,hold=held,issues=issues,sampled=sum(r.get('sampled',0) for r in rows.values()))
        if d['done']==len(rows) or (issues and not busy):
            put(f,dict(d,finished=time.time()));return
        put(f,d)
        time.sleep(5)
if __name__=='__main__':main()
