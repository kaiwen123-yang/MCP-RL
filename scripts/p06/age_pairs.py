"""Paired XDR event comparison by physical parent and by seed. No new predictions."""
from night_native import cmd,dst
import json,subprocess,csv,statistics,collections
source=r'''
from pathlib import Path as P
import json,hashlib,csv,collections
B=P('/root/autodl-tmp')
pool=B/'MCP-RL-w61-joint/work/w61/pool/jobs'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rows=[];ds={}
for p in sorted([*pool.glob('P04-dev-S6-cross-*.json'),*pool.glob('P04-dev-S6-delay-native-*.json')]):
    lease=read(p)
    if lease['state']!='ended':continue
    assert lease['exit_code']==0
    d=P(lease['runtime'])/'work/p04'/p.stem
    r=read(d/'receipt.json')
    def table(name):
        assert sha(d/name)==r['files'][name]
        with (d/name).open(encoding='utf-8-sig')as stream:yield from csv.DictReader(stream)
    tag='cases.csv' if r['arm']=='native' else 'inputs.csv'
    for q in table(tag):
        k=(q['parent'],q['branch'],q['domain'])
        h=q.get('data_hash') or q['sha']
        assert ds.setdefault(k,h)==h
    lab=collections.defaultdict(lambda:[0,0,0])
    for q in table('events.csv'):
        if q['rule'] not in ('persist6','adaptive','pd9'):continue
        assert not q['censor'] and q['truth_ms']!=''
        k=(q['domain'],q['parent'],q.get('model',r['arm']),q['rule'])
        v=lab[k]
        v[0]+=int(q['verified']=='True');v[1]+=int(q['before']=='True');v[2]+=1
    for (domain,parent,model,rule),v in lab.items():
        assert v[2]==8
        rows.append([domain,parent,model,rule,r['seed'],*v])
print(json.dumps(rows))
'''
if __name__=='__main__':
    rows=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=source.encode()))
    key=collections.defaultdict(list)
    for domain,parent,model,rule,seed,ok,early,n in rows:
        key[domain,model,rule,parent].append(ok)
    out=[]
    for dom in sorted(set(k[0] for k in key)):
        parents=sorted(set(k[3]for k in key if k[0]==dom))
        assert len(parents)==70
        for arm,rule,ctl,ref in [('age','persist6','plain','persist6'),('joint','persist6','age','persist6'),
            ('age','persist6','age','pd9'),('joint','persist6','joint','pd9'),('joint','adaptive','joint','persist6')]:
            a=[key[dom,arm,rule,i]for i in parents]
            b=[key[dom,ctl,ref,i]for i in parents]
            assert all(len(row)==3 for row in a+b)
            diff=[sum(i)-sum(j)for i,j in zip(a,b)]
            out.append(dict(domain=dom,model=arm,rule=rule,reference=ctl,reference_rule=ref,
                n_parent=len(parents),up=sum(d>0 for d in diff),same=diff.count(0),down=sum(d<0 for d in diff),
                mean_out_of_560=sum(map(sum,a))/3,ref_out_of_560=sum(map(sum,b))/3,
                median_parent_gain_out_of_8=statistics.median(diff)/3))
    with (dst/'age-by-parent.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        w.writeheader();w.writerows(out)
    print(len(out),'paired comparisons')
