"""On a PC, fetch P05 status and receipts through the configured SSH alias, without copying training assets."""
import json,sys,subprocess as sp
from pathlib import Path
REMOTE=r'''
from pathlib import Path as P
import subprocess as sp,json,datetime as dt,collections,os,hashlib
R=P('/root/autodl-tmp');J=R/'MCP-RL-w61-joint/work/w61/pool/jobs'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
d=dict(when=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds'),
  gpu=sp.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,power.draw','--format=csv,noheader'],text=True).strip(),
  busy={},training={},queues={},jobs={},receipts={},xdr=[],xdr_detail=[],errors=[])
for p in sorted(R.glob('MCP-RL-p04-*/work/p04/X5-*/status.json')):
    x=read(p)
    d['queues'][p.parent.name]=dict(source=x['source'],states=collections.Counter(t['state']for t in x['rows'].values()),
       path=str(p.relative_to(R)),held=x['held'],issues=x['issues'],stamp=x['at'])
for f in sorted(J.glob('P04-dev-*.json')):
    j=read(f);k=f.stem;v=P(j['runtime'])/'work/p04'/k
    if j['state']=='running':
        d['busy'][k]=dict(gpu_mib_requested=j['demand']['gpu_mib'],pid=j['pid'])
        if (v/'live.json').exists() and ('-E12-' in k or '-X5-' in k):
            z=read(v/'live.json');d['training'][k]={a:z[a]for a in ('step','update','samples_s','reserved','elapsed_s','phase','at')if a in z}
    if k.startswith('P04-dev-XDR-'):
        if (v/'result.json').is_file() or (v/'status.json').is_file():
            p=v/('result.json'if (v/'result.json').is_file()else 'status.json')
            u=read(p)
            d['xdr'].append(dict(id=k,state=j['state'],stage=u['status'],n=len(u['rows']),tier=u['spec']['domain']['tier'],closed=(p.name=='result.json'),
                               eligible=u.get('entry_qualified'),blocked=u.get('blocked'),rejected=u.get('unissued'),cause=u.get('failure_class')))
            if p.name=='result.json':
                for name,t in u['rows'].items():
                    d['xdr_detail'].append(dict(id=k,key=name,tier=u['spec']['domain']['tier'],**{g:t.get(g)for g in ('success','restart','still200','strict_brake_eligible','hold_violation','peak_force_N','directed_progress_m','failure_class')}))
    if not k.startswith('P04-dev-X5-'):continue
    state=d['jobs'][k]=dict(source=P(j['runtime']).name[-12:],state=j['state'],exit=j.get('exit_code'),start=j.get('started'),end=j.get('ended'))
    if (v/'start.json').exists()and k.startswith('P04-dev-X5-fit-'):state['cfg']=read(v/'start.json')
    if j['state']=='ended':
        if j['exit_code']!=0:
            d['errors'].append(dict(id=k,original=read(v/'error.json')if(v/'error.json').exists()else None))
            continue
        p=v/'receipt.json';r=read(p)
        assert r['id']==k and r['ok'] and r['source'][:12]==state['source']
        state.update(receipt=sha(p))
        if k.startswith('P04-dev-X5-mem-')or k.split('X5-')[-1]in ('bench-r1','choice','soil-data','soil-check','matched'):
            d['receipts'][k]=r
        if k.startswith('P04-dev-X5-test-')and (v/'summary.json').exists():
            d['receipts'][k]=dict(r,scores=read(v/'summary.json'))
        if k.startswith('P04-dev-X5-cross-')and (v/'summary.csv').exists():
            d['receipts'][k]=dict(r,summary=(v/'summary.csv').read_text(encoding='utf-8-sig'))
z=read(R/'P04-release-20261212-d57/delivery.json')
d['delivery']={k:z[k]for k in ('at','verified','bytes','issues','recovered')}
d['delivery']['assets']=[u for u in z['assets'] if u['name'].startswith('P04-dev-X5-')]
src=R/'MCP-RL-p04-2acbe84bb84e/work/p04/xdr/status.json'
if src.exists():
 u=read(src);d['xdr_queue']={k:u.get(k)for k in ('updated','done','closed','planned','active','hold','issues','opened_through')}
print(json.dumps(d,allow_nan=False))
'''
def collect():
    cmd="cd /root/autodl-tmp; export CODEX_HOOK=0; nice -n 16 MCP-RL-p04-b739cfaa183e/work/envs/d57/bin/python -B -"
    data=json.loads(sp.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=REMOTE.encode()))
    root=Path(__file__).resolve().parents[2]/'results/terrain_memory/p05'
    root.mkdir(parents=True,exist_ok=True)
    def save(file,obj):
        f=root/file;f.parent.mkdir(parents=True,exist_ok=True)
        tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=1,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf8')
        tmp.replace(f)
    for k,v in data.pop('receipts').items():save('receipts/'+k[11:]+'.json',v)
    save('delivery.json',data.pop('delivery'))
    save('snapshot.json',data)
    print(data['when'],data['gpu'],data.get('xdr_queue'))
    print([(k,q['states'])for k,q in data['queues'].items()])
    print('running',len(data['busy']),[(k,t.get('update',t.get('step')))for k,t in data['training'].items()])
if __name__=='__main__':collect()
