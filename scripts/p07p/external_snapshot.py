"""Single PC-side P7X read. No scheduler, upload or deletion. Use after the laptop reconnects."""
from pathlib import Path
import csv,json,subprocess as sp,time
REMOTE=r"""
import datetime,json,hashlib,os,subprocess as sp
from pathlib import Path
B=Path('/root/autodl-tmp')
R='2cf62c9ff9ccbd0d32032b316086733fbd8ded05'
P=B/('MCP-RL-p04-'+R[:12]);D=P/'work/p04/P7X-queue';J=B/'MCP-RL-w61-joint/work/w61/pool/jobs'
UP=B/'MCP-RL-p04-792db3025807/work/p04/P7-queue'
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(b,reason):
    if not b:raise RuntimeError(reason)
state=get(D/'status.json');plan=get(D/'plan.json')
check(state['source']==R==plan['source']==sp.check_output(['git','-C',str(P),'rev-parse','HEAD'],text=True).strip(),'P7X root changed')
check(sha(D/'plan.json')==state['plan']=='0473b294e04b842f413342cf894fcd376cf3608afe2ed3f2fbb827410720eba5','P7X plan changed')
prior=get(UP/'status.json')
up={k:prior.get(k)for k in ['source','done','outcome','issues','held','finished','active']}
owner=[int(s.split()[4])for s in Path('/proc/locks').read_text().splitlines()if ':%s '%(D/'owner.lock').stat().st_ino in s]
result=dict(at=datetime.datetime.now().astimezone().isoformat(),state=state,owner=owner,prior=up,delivery={},rows=[],policies=[])
for f in sorted(J.glob('P04-dev-P7X-*.json')):
    key=f.stem;lease=get(f);folder=P/'work/p04'/key;r=state['rows'][key]
    check(lease['runtime']==str(P) and lease['job']==key and (folder.parent/(key+'.issued')).read_text().strip()==R,'unexpected ticket')
    check(prior.get('finished') and prior['done']==54 and prior['finished']<datetime.datetime.fromisoformat(lease['registered']).timestamp()+1,'overlap')
    if r['stage']!='done':continue
    file=folder/'result.json';v=get(file)
    check(lease['state']=='ended' and lease['exit_code']==0 and sha(f)==r['lease']and sha(file)==r['receipt'],'receipt')
    check(v['source']==R and v['checkpoint']==state['ready']['checkpoint']and v['weights_sha']==state['ready']['weights'],'weights')
    delivery=B/'P04-release-20261212-d57/complete'/f.name
    if delivery.is_file():
        x=get(delivery);check(x['ticket_sha256']==sha(f) and x['job']==key and x['source']==R,'delivery')
        result['delivery'][key]=[{k:l[k]for k in ('tag','rid','id','name','size','sha256','url')}for l in x['assets']]
    cfg=get(folder/'assignment.json');idx=cfg['parent']
    check(key==f'P04-dev-P7X-x-{idx:03d}' and cfg['domain']['levels']==plan['factors'][idx-700],'factor matching')
    common=dict(parent=idx,medium=cfg['medium'],route=cfg['route'],profile=cfg['profile'],load=cfg['load_kg'],mu=cfg['domain']['hard_mu'])
    if v['status']!='complete':
        result['rows'].append(dict(common,status=v['status'],reason=v.get('reason'),physical=0,unissued=v['unissued']))
        continue
    check(v['physical']+len(v['aliases'])==24 and sha(folder/'panel.json')==v['panel'],'panel count')
    data=get(folder/'panel.json')
    for card,arms in data['arms'].items():
        for label,item in arms.items():
            ident=card+'-'+label;actual=v['aliases'].get(ident,ident)
            file=folder/actual/'result.json'
            check(sha(file)==item['file_sha'] and item['h']==get(file.parent/'hierarchy.json'),'position receipt')
            h=item['h'];event=item['event']
            check(h['weights']==v['weights_sha'],'per-branch weights')
            if 'proposal'in h:
                ev=next(x for x in get(file.parent/'consumption.json')['commits'] if x['issued']==h['tick'])
                check(h['proposal']==ev['action']and ev['lift']==event['lift'],'control not consumed')
            b={k:item.get(k)for k in ['success','stop','steps','peak','postpeak','j20','work','slip','m','score','n','hard','port','brakes']}
            b.update(common,card=card,arm=label,actual=actual,physical=int(ident==actual),sha=sha(file),
                     first_ms=get(file)['first_lift_ms'] if 'first_lift_ms'in get(file)else None,
                     fourth_ms=item['fourth']['confirmed_ms'] if item['fourth']else None)
            result['rows'].append(b)
        pred=v['policy_estimates'][card]
        if not pred['opportunity']:continue
        for policy,details in pred['policies'].items():
            a,b=arms[details['commit']],arms[details['wait']]
            p=details['p_wait'];score=(1-p)*a['score']+p*b['score']
            check(abs(score-details['expected_score'])<1e-10,'mixed strategy')
            p0=pred['uniform'];check(details['common_draw']==(details['wait']if p0<p else details['commit']),'common draw')
            result['policies'].append(dict(common,**details,policy=policy,card=card,
                gate_policy_interaction=pred['gate_x_conditional'],deterministic=pred['deterministic'],
                deterministic_score=arms[pred['deterministic']]['score'],fixed_score=arms['fixed']['score']))
print(json.dumps(result,allow_nan=False))
"""
def collect():
    c='export CODEX_HOOK=0; /root/miniconda3/bin/python -B -'
    obj=json.loads(sp.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',c],input=REMOTE.encode()))
    cache={};verified={}
    for k,items in obj['delivery'].items():
        for x in items:
            rid=x['rid']
            if rid not in cache:
                for i in range(3):
                    try:
                        r=json.loads(sp.check_output(['gh','api','repos/kaiwen123-yang/MCP-RL/releases/'+str(rid)]))
                        assert r['tag_name']==x['tag'] and not r['draft']
                        cache[rid]={a['id']:a for a in r['assets']}
                        break
                    except Exception:
                        if i==2:raise
            a=cache[rid][x['id']]
            assert a['name']==x['name'] and a['size']==x['size']and a['digest']=='sha256:'+x['sha256']
            assert a['state']=='uploaded'and a['browser_download_url']==x['url'] and a['id']not in verified
            verified[a['id']]=a['size']
    obj.update(verified=len(verified),bytes=sum(verified.values()),method='GitHub asset metadata with SHA256')
    out=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07p/external'
    out.mkdir(parents=True,exist_ok=True)
    for name in ['rows','policies']:
        a=obj.pop(name)
        if a:
            with (out/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
                w=csv.DictWriter(f,list(dict.fromkeys(k for x in a for k in x)),lineterminator='\n')
                w.writeheader();w.writerows(a)
        obj[name+'_count']=len(a)
    (out/'status.json').write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    print(obj['at'],obj['owner'],obj['prior'],obj['state']['phase'],obj['state']['issues'],obj['state']['active'],obj['rows_count'],obj['verified'])
if __name__=='__main__':collect()
