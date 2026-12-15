"""Verify the completed P7 and P7X files read-only via SSH. No model evaluation or simulator calls."""
from pathlib import Path
import json, hashlib, subprocess as sp, csv, sys, ast

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/terrain_memory/p07/final/decision'
PPO=Path(sys.argv[1]) if len(sys.argv)>1 else Path('D:/Codex/P07-ppo-20261214')
def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=1,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def write(name,data):
    cols=list(dict.fromkeys(k for x in data for k in x))
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n')
        w.writeheader(); w.writerows(data)
CHECKS=r"""
# Audit the shuttered training chain and wait/observation matching, without loading any model.
def shaobj(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
src=UP.parent
ready=state['ready']
p7=[]
for row in ready['batches']:
    i=row['batch'];f=src/('P04-dev-P7-update-%02d'%i)/'result.json'
    data=get(f)
    check(sha(f)==row['receipt'] and shaobj(data['weights'])==row['weights'],'training freeze')
    check(data['n']==8 and data['weights']['version']==min(4,i+1) and data['accepted_steps']==row['accepted_steps'],'training version')
    if i>=4:check(ready['weights']==row['weights'] and data['heldout'] and data['accepted_steps']==0,'heldout weights')
    for ob in data['inputs']:
        check(ob['sha']==prior['rows']['P04-dev-P7-h-%03d'%ob['parent']]['receipt_sha'],'train input receipt')
        p7.append(dict(batch=i,**{k:ob[k] for k in ['parent','sha','card','medium','background','information','total','wait_prob','observed_effect']}))
check(len(p7)==48 and ready['batches'][3]['receipt']==ready['checkpoint'],'frozen chain')
result.update(p7_inputs=p7,prefix_proofs=[])
for row,info in state['rows'].items():
    folder=P/'work/p04'/row
    f=folder/'result.json';v=get(f)
    if v['status']!='complete':continue
    panel=get(folder/'panel.json')
    for card,arms in panel['arms'].items():
        start=arms['fixed']['h'];t=start['t0']; arrival=arms['w1']['h']['received']
        check(len(start['first'])==len(arrival)==217,'input sizes')
        check(len(arms)==12 and v['physical']==24 and not v['aliases'],'unaccounted alias')
        zz=[63,66,69,72]; delays=set()
        for a,r in arms.items():
            h=r['h']
            check(all(h[k]==start[k]for k in ['first','gate_u','epsilon','t0','prob_wait']),'first observation, shared noise')
            if a=='fixed':continue
            wait,trained,stale,bit,noise=plan['arms'][a]
            check(h['op']==plan['arms'][a] and h['conditional'][-2:]==[wait,bit],'registered controls')
            check(h['received']==(arrival if wait else start['first']),'arrival mismatch')
            check(all(h['used'][j]==(start['first'][j] if stale and j in zz else h['received'][j])for j in range(217)),'mask')
            check((h['tick']>=t+38 if wait else h['tick']==t),'wait time')
            if wait:
                commits=get(folder/(card+'-'+a)/'consumption.json')['commits']
                intent=next(r for r in commits if r['issued']==t)
                check(intent['mode']==1 and abs(intent['action'][-1]-.076)<1.e-12,'nominal wait')
            delays.add(h['tick']-t)
        check(len(delays)==2 and min(delays)==0 and max(delays)>=38,'different wait times')
        fail=[get(folder/(card+'-'+a)/'result.json')for a,r in arms.items()if not r['success']]
        result['prefix_proofs'].append(dict(parent=int(row[-3:]),card=card,tick=t,nominal_wait_ms=76,wait_ms=2*max(delays),arrival_sha=shaobj(arrival),
            first_sha=shaobj(start['first']),max_vertical_change_N=max(abs(arrival[j]-start['first'][j]) for j in zz),
            uniform=start['gate_u'],p_wait=start['prob_wait'],unpassed=len(fail),
            failure_classes=','.join(sorted(set(x['failure_class']for x in fail))),
            failed_hold_max_rate_rad_s=max([x['hold_last200']['actual_max_rate_rad_s']for x in fail],default=None),
            failed_hold_min_rate_rad_s=min([x['hold_last200']['actual_max_rate_rad_s']for x in fail],default=None),
            failed_hold_max_speed_m_s=max([x['hold_last200']['actual_max_speed_m_s']for x in fail],default=None)))
"""
def remote(script):
    filename='scripts/p07p/'+script+'.py'
    raw=sp.check_output(['git','-C',str(PPO),'show','f090d07235f8e9d9ab5ccef8a5b16ba5bc4c3f66:'+filename])
    text=next(ast.literal_eval(a.value) for a in ast.parse(raw).body if isinstance(a,ast.Assign) and a.targets[0].id=='REMOTE')
    if script=='external_snapshot':
        assert text.count("print(json.dumps(result,allow_nan=False))")==1
        text=text.replace("print(json.dumps(result,allow_nan=False))",CHECKS+"print(json.dumps(result,allow_nan=False))")
    cmd="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; exec nice -n 15 ionice -c 3 /root/miniconda3/bin/python -B -"
    x=json.loads(sp.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=text.encode()))
    x['audit_code_sha256']=hashlib.sha256(raw).hexdigest()
    return x
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    x=remote('external_snapshot')
    print(x['at'],x['state']['phase'],len(x['rows']),len(x['policies']),len(x['delivery']))
    assert len(x['state']['rows'])==64 and all(v['stage']=='done' for v in x['state']['rows'].values())
    for k in ['rows','policies']:write('P7X-'+k+'.csv',x.pop(k))
    write('P7-inputs.csv',x.pop('p7_inputs'));write('P7X-prefix.csv',x.pop('prefix_proofs'))
    save('P7X-proof.json',x)
    a=remote('snapshot')
    print(a['at'],len(a['leases']),len(a['branches']),len(a['paired']))
    assert len(a['leases'])==54 and len(a['branches'])==192 and len(a['paired'])==48
    for k in ['branches','paired']:write('P7-'+k+'.csv',a.pop(k))
    save('P7-proof.json',a)
