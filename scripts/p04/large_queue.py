"""LF65 two-arm execution only. Training and score sources may be separately frozen."""
import time,fcntl,os,sys,subprocess as sp
from pathlib import Path
from p02x.resident import POOL,ROOT,read,put,head,FLAGS
from p02x.ladder import sha
REV=head()
JOBS=POOL/'jobs'
OUT=ROOT/'work/p04'
TRAIN='p04.large.large_train'
EVAL='p04.large.large_eval'
ARMS=('free','ordered')
VOLUME=38912
def ck(b,reason):
    if not b:raise ValueError(reason)
def key(method,task):
    return 'P04-dev-'+('LF' if task=='train' else 'LFeval')+'-'+method+'-7651'
def gpu():
    s=sp.check_output(['nvidia-smi','--query-gpu=memory.free,memory.used,utilization.gpu,power.draw',
                        '--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]
    return dict(zip(('free_mib','used_mib','busy_percent','power_W'),map(float,s.split(','))))
def finished(k):
    f=JOBS/(k+'.json')
    if not f.exists():return None
    t=read(f)
    if t['state']!='ended':return None
    ck(t['job']==k and t['exit_code']==0,'nonzero '+k)
    r=Path(t['runtime'])/'work/p04'/k
    rec=r/'receipt.json'
    ck(rec.is_file(),'no receipt '+k)
    return r,read(rec)
def verify_training(method):
    k=key(method,'train');a=finished(k)
    if not a:return None
    d,r=a
    ck(r.get('ok') and r['id']==k and r['optimizer_steps']==4096 and r['windows']==8388608,'training ledger')
    ck(d.parents[2].name.endswith(r['source'][:12]) and r['checkpoint']==sha(d/'weights.pt') and
       r['resume_sha256']==sha(d/'resume.pt'),'weights and resume digest')
    return r
def observe(k,task,method,r,proc):
    f=JOBS/(k+'.json');dest=OUT/k
    if not f.exists():
        if r['state']=='submitted' and proc and proc.poll() is None:return
        ck(r['state']=='pending' and not (OUT/(k+'.issued')).exists(),'lost dispatch')
        return
    t=read(f)
    ck(t['job']==k and t['runtime']==str(ROOT) and t['command'][1:]==['-B','-u','-m',TRAIN if task=='train' else EVAL,method,'7651'],'identity')
    r.update(state=t['state'],pid=t.get('pid'),started=t.get('started'))
    if (dest/'live.json').exists():
        v=read(dest/'live.json')
        for a in ['phase','step','optimizer_steps','loss','elapsed_s','peak_reserved_mib','peak_allocated_mib','samples_s','sampled']:
            if a in v:r[a]=v[a]
        if task=='train' and 'step' in r and 'elapsed_s' in r and 0<r['step']<=4096:
            r['remaining_s_at_mean_rate']=r['elapsed_s']*(4096/r['step']-1)
    if t['state']!='ended':
        ck(Path('/proc',str(t['owner_pid'])).exists(),'missing lease owner');return
    ck(t['exit_code']==0,'worker exit '+str(t['exit_code']))
    if task=='train':
        rec=verify_training(method)
        r.update(checkpoint=rec['checkpoint'],training_steps=rec['optimizer_steps'])
    else:
        rec=read(dest/'receipt.json')
        ck(rec.get('ok') and rec.get('id')==k,'evaluation integrity')
    r.update(state='done',lease_sha=sha(f),receipt_sha=sha(dest/'receipt.json'))
def main(task):
    ck(task in ('train','eval') and os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0' and ROOT.name.endswith(REV[:12]),'frozen runtime')
    module=TRAIN if task=='train' else EVAL
    path=ROOT/'scripts/p04/large'/('large_'+task+'.py')
    ck(path.is_file(),'not frozen')
    place=OUT/('lf-'+task);place.mkdir(exist_ok=True)
    lock=(JOBS.parent/('p04-lf-'+task+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=dict(source=REV,driver_sha=sha(path),stage=task,module=module,seed=7651,
        roles=list(ARMS),jobs=[key(a,task) for a in ARMS],resources=[2,6,VOLUME,3] if task=='train' else [2,5,8192,2])
    reg=place/'plan.json';out=place/'status.json'
    if not reg.exists():put(reg,plan)
    ck(read(reg)==plan,'source drift')
    doc=read(out) if out.exists() else dict(source=REV,plan_sha=sha(reg),rows={k:dict(state='pending') for k in plan['jobs']},**FLAGS)
    ck(doc['source']==REV and doc['plan_sha']==sha(reg),'drift')
    rows=doc['rows'];children={};terminal={'blocked','done','reconcile'}
    while True:
        for p in children.values():p.poll()
        for method in ARMS:
            k=key(method,task);r=rows[k]
            if r['state'] in terminal:continue
            try:observe(k,task,method,r,children.get(k))
            except Exception as e:r.update(state='reconcile',reason=repr(e))
        doc.update(updated=time.time(),gpu=gpu(),hold=(place/'HOLD').exists())
        for method in ARMS:
            k=key(method,task);r=rows[k]
            if r['state']!='pending' or doc['hold']:continue
            if task=='train' and method=='ordered':
                first=rows[key('free',task)]
                if first['state'] in ('blocked','reconcile'):
                    r.update(state='blocked',reason='check shared training path first');continue
                if first['state']!='done':
                    if first.get('step',0)<100 or first.get('peak_reserved_mib',0)<=0:continue
                    if doc['gpu']['free_mib']<max(VOLUME,1.12*first['peak_reserved_mib'])+4096:continue
                    doc.setdefault('paired_admission',dict(first_step=first['step'],first_reserved_mib=first['peak_reserved_mib'],gpu=doc['gpu']))
            if task=='eval':
                try:prior=verify_training(method)
                except Exception as e:r.update(state='blocked',reason=repr(e));continue
                if not prior:continue
                r.update(training=prior['source'],checkpoint=prior['checkpoint'])
            ck(not (JOBS/(k+'.json')).exists() and not list(ROOT.parent.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'prior identity')
            args=['bash','scripts/p04/launch.sh',k,*map(str,plan['resources']),module,method,'7651']
            r.update(state='submitted',at=time.time());put(out,doc)
            children[k]=sp.Popen(args,cwd=ROOT,env=dict(os.environ,P04_SHA=REV,CODEX_HOOK='0'))
            print(k,children[k].pid,flush=True)
        doc.update(done=sum(x['state']=='done' for x in rows.values()),issues=[k for k,v in rows.items() if v['state'] in ('blocked','reconcile')])
        if all(x['state'] in terminal for x in rows.values()):
            put(out,dict(doc,finished=time.time()));break
        put(out,doc);time.sleep(10)
if __name__=='__main__':main(sys.argv[1])
