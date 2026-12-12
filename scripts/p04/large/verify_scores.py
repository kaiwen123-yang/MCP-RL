"""Rebuild the LF65 paired readout from compact receipts.

Run --fetch on the PC to verify the original CSVs by SSH, returning only
per-parent counts. Running without the flag uses the published counts.
"""
from pathlib import Path
import csv, hashlib, io, json, subprocess, sys
from statistics import mean
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[3]
DIR=ROOT/'results/terrain_memory/p04/large'
HARD=ROOT/'docs/research/20261212-p04/LF/困难窗口.csv'
ARMS=('free','ordered')
CASES=['clean','sensor0','sensor1','link0','link1','combined0','combined1','strong0','strong1']
READS=('pair50','cal50','pair90','cal90','median','lower_q10')
REGIMES={'clean':['clean'],**{k:[k+'0',k+'1'] for k in ('sensor','link','combined','strong')}}
def require(x,message):
    if not x:raise ValueError(message)
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dump(name,rows):
    with (DIR/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def signed():
    training=[];evals=[];summaries={}
    for arm in ARMS:
        train='LF-'+arm+'-7651';ev='LFeval-'+arm+'-7651'
        t=load(DIR/(train+'.json'));e=load(DIR/(ev+'.json'))
        summ=DIR/(ev+'-summary.json');c=DIR/(ev+'-common.json')
        s=load(summ);cc=load(c)
        require(t['ok'] and t['roundtrip'] and t['parameters']==72679405 and t['optimizer_steps']==4096 and
                t['windows']==8388608 and t['training_complete'] and not t['evaluation_complete'],'training scope')
        require(t['id']=='P04-dev-'+train and e['id']==s['id']=='P04-dev-'+ev and t['method']==e['method']==arm,'id')
        require(e['ok'] and e['model_source']==t['source'] and e['optimizer_steps']==e['new_physics']==0 and not e['closed_loop'],'scoring scope')
        require(t['checkpoint']==s['checkpoint']==e['checkpoint']==cc['weight_sha']==t['files']['weights.pt'] and
                t['files']['resume.pt']==t['resume_sha256'] and t['initial_sha256']!=t['final_parameters'],'checkpoint')
        require(e['files']['summary.json']==sha(summ) and e['files']['common/scores.json']==sha(c)
                and e['files']['input_hashes.csv']==s['obs_hash'],'evaluation contents')
        require(s['roster_sha']==cc['roster_sha256']=='63cca1e312c1f122051a59d8117cd77e2d0f7dfe14c516e4b2440db873dc289b','roster')
        require(t['sample_sha256']==s['sampled'] and t['domain_sample_sha']==s['domain_sample_sha'] and t['initial_sha256']==s['initial'],'conditioning')
        require(set(s['results'])==set(CASES),'nine views')
        for f,k in [('large_eval.py','scorer_sha'),('large_train.py','train_sha'),('large_data.py','data_sha'),('large_model.py','model_sha')]:
            require(hashlib.sha256((Path(__file__).parent/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==(e if k=='scorer_sha' else t)[k],f)
        training.append(t);evals.append(e);summaries[arm]=s
    for k in ('initial_sha256','sample_sha256','domain_sample_sha','streams_sha','manifest','source','seed','train_n','train_parents'):
        require(training[0][k]==training[1][k],k)
    require(training[0]['final_parameters']!=training[1]['final_parameters'] and evals[0]['source']==evals[1]['source'],'weights and scorer')
    require(summaries['free']['obs_hash']==summaries['ordered']['obs_hash'],'inputs')
    return training,evals,summaries

# Keep raw windows, events, signals and weights on D57. Only bucket counts leave.
REDUCE=r"""
import csv,hashlib,json,collections
from pathlib import Path
base=Path('/root/autodl-tmp')
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(x):
 if not x:raise ValueError('scoring audit')
def truth(x):
 check(x in ('True','False'));return x=='True'
def reduce(arm):
 k='P04-dev-LFeval-'+arm+'-7651'
 t=read(base/'MCP-RL-w61-joint/work/w61/pool/jobs'/(k+'.json'))
 check(t['state']=='ended' and t['exit_code']==0 and t['job']==k)
 d=Path(t['runtime'])/'work/p04'/k
 e=read(d/'receipt.json')
 def table(n,expected):
  f=d/(n+'.csv');check(sha(f)==e['files'][f.name])
  with f.open(encoding='utf-8-sig',newline='') as stream:r=list(csv.DictReader(stream))
  check(len(r)==expected);return r
 obs=table('input_hashes',1368)
 known={};ages=collections.defaultdict(int)
 for v in obs:
  key=v['split'],v['branch'],v['parent']
  check(v['labels']==known.setdefault(key,v['labels']))
  ages[v['split']+'-'+v['domain']]=max(ages[v['split']+'-'+v['domain']],int(v['max_lag']))
 check(len(known)==152 and len({(v['split'],v['branch'],v['parent'],v['domain']) for v in obs})==1368)
 ws=table('windows',792)
 gs=table('gates',4941)
 if arm=='ordered':
  check(all(v['p20']==v['projected_p20'] for v in gs))
  for field in ('brier10','brier20','all_intervals'):
   check(all(v['sum_'+field]==v['sum_projected_'+field] for v in ws))
 roster=hashlib.sha256()
 groups=collections.defaultdict(collections.Counter)
 pairs={};projection_changes=collections.Counter()
 for n,count in [('events',8262),('probes',22356)]:
  for v in table(n,count):
   rule=v['rule']
   key=v['parent'],v['branch'],v['ordinal'],v['domain'],v.get('probe'),v.get('pair'),v.get('k')
   roster.update(repr((key,rule,v.get('censor'),v.get('truth_ms'),v.get('target_sha'),v.get('label'))).encode())
   if rule.startswith(('pair','cal')):
    cmp=(n,key,rule[-2:]);value=tuple((k,x) for k,x in v.items() if k!='rule')
    previous=pairs.setdefault(cmp,value)
    if arm=='ordered':check(previous==value)
    if rule.startswith('cal'):
     metric='passed' if n=='probes' else 'detected_ms'
     projection_changes[n+'_'+rule]+=int(dict(previous)[metric]!=v[metric])
   g=groups[v['domain'],rule,v['parent']]
   if n=='events':
    if v['censor']:g['censored']+=1;continue
    check(bool(v['truth_ms']))
    g['n']+=1
    for m in ('strict','match10','reported_before','not_sustained','early10','late10','miss'):
     g[m]+=int(truth(v[m]))
   elif v['probe'] in ('hard_positive','hard_negative'):
    label,bucket,identity=hard[v['target_sha']]
    check(label==v['label'] and identity==[v[j] for j in ('parent','branch','k','pair')])
    p=truth(v['passed'])
    if truth(label):g['positive']+=1;g['fn']+=int(not p)
    else:g['negative']+=1;g['fp']+=int(p);g[bucket]+=int(p);g['n_'+bucket]+=1
 rows=[dict(domain=u,rule=r,parent=p,**v) for (u,r,p),v in sorted(groups.items())]
 for v in gs:
  for thresh in ('50','90'):
   projection_changes['gates_cal'+thresh]+=int(v['would_veto'+thresh]!=v['projected_veto'+thresh])
 return dict(projection_changes=projection_changes,receipt=sha(d/'receipt.json'),roster=roster.hexdigest(),ages=ages,rows=rows)
print(json.dumps({a:reduce(a) for a in ('free','ordered')}))
"""
def fetch():
    with HARD.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    hard={r['hash']:[r['label'],'deep' if int(r['misses_below_90pct_cut']) else 'hidden' if r['endpoint21_ok']=='True' else 'visible',
                     [r[k] for k in ('parent','branch','k','pair')]] for r in raw}
    require(len(hard)==202,'P1 identities')
    cmd=['ssh','-T','autodl-d57','export CODEX_HOOK=0; /root/miniconda3/bin/python -B -']
    out=json.loads(subprocess.check_output(cmd,input=('hard='+repr(hard)+'\n'+REDUCE).encode()))
    (DIR/'parent_counts.json').write_bytes((json.dumps(out,sort_keys=True,separators=(',',':'))+'\n').encode())

def balance(group):
    return .5*(mean(x['fp']/x['negative'] for x in group if x.get('negative'))+
               mean(x['fn']/x['positive'] for x in group if x.get('positive')))
def audit():
    tr,er,s=signed()
    if '--fetch' in sys.argv:fetch()
    detail=load(DIR/'parent_counts.json')
    require(detail['free']['roster']==detail['ordered']['roster'] and detail['free']['ages']==detail['ordered']['ages'],'manifest')
    rows=[];methods=[('free','pair50'),('free','cal50'),('ordered','pair50')]
    for arm in ARMS:
        rec=detail[arm]
        require(rec['receipt']==sha(DIR/f'LFeval-{arm}-7651.json'),'receipt hash')
        for dom in CASES:
            v=s[arm]['results'][dom];m=v['pressure_parent'];g=v['gate']
            require(g['native']==549,'native gates')
            if arm=='ordered':
                require(m['illegitimate_mass']==0 and g['would_veto50']==g['projected_veto50'],'ordering')
                for z in ('50','90'):
                    for k in ('events','challenge'):require(v[k]['pair'+z]==v[k]['cal'+z],'ordered projection')
            for rule in READS:
                t=v['events'][rule];u=v['challenge'][rule]
                group=[x for x in rec['rows'] if x['rule']==rule and x['domain']==dom]
                def total(key):return sum(x.get(key,0) for x in group)
                for k in ('n','censored','strict','match10','reported_before','not_sustained','early10','late10','miss'):
                    require(t[k]==total(k),k)
                require(t['n']==150 and t['censored']==3 and u['false_pos']==total('fp') and u['false_neg']==total('fn'),'counts')
                require(total('positive')==106 and total('negative')==96 and total('n_hidden')==25 and
                        total('n_visible')==40 and total('n_deep')==31 and abs(balance(group)-u['balanced_error'])<1.e-10,'challenge stratification')
                projected=rule.startswith('cal')
                use_joint=rule.startswith(('cal','pair'))
                def p(k):return m[('projected_' if projected else '')+k] if use_joint else None
                rows.append(dict(arm=arm,rule=rule,domain=dom,force_N=m['force'],switch_N=m['switch'],
                    brier10=p('brier10'),brier20=p('brier20'),all_intervals=p('all_intervals'),
                    original_illegal_mass=m['illegitimate_mass'],gate_veto=g[('projected_veto' if projected else 'would_veto')+rule[-2:]] if use_joint else None,
                    **t,**u,fp_hidden=total('hidden'),fp_visible=total('visible'),fp_deep=total('deep')))
    dump('readouts.csv',rows)
    for arm in ARMS:
        classic=load(DIR/f'LFeval-{arm}-7651-common.json')['stress']
        for rule in ('median','lower_q10'):
            t=classic['events'][rule]
            x=next(q for q in rows if q['arm']==arm and q['rule']==rule and q['domain']=='clean')
            require([t[k] for k in ('positive','within10','within10_confirmed_and_sustained','detected_without_sustained','miss')]==
                    [x[k] for k in ('n','match10','strict','not_sustained','miss')],'shared protocol discrepancy')
    avg=[];byid={}
    for arm,rule in methods+[(a,v) for a in ARMS for v in ('median','lower_q10')]:
        for group,doms in REGIMES.items():
            z=[q for q in rows if q['rule']==rule and q['domain'] in doms and q['arm']==arm]
            require(len(z)==len(doms),'repeat count')
            row=dict(arm=arm,rule=rule,group=group)
            for k in ('force_N','switch_N','brier10','brier20','all_intervals','gate_veto','strict','match10','reported_before',
                      'not_sustained','early10','late10','miss','false_pos','false_neg','balanced_error','fp_hidden','fp_visible','fp_deep'):
                row[k]=mean(t[k] for t in z) if all(t[k] is not None for t in z) else None
            avg.append(row);byid[arm,rule,group]=row
    dump('groups.csv',avg)
    sensitivity=[]
    for arm,rule in methods[:2]:
        for group,doms in REGIMES.items():
            def cells(a,r,u):return [x for x in detail[a]['rows'] if x['rule']==r and x['domain']==u]
            for endpoint in ('strict_fraction','balanced_error'):
                key='n' if endpoint=='strict_fraction' else 'negative'
                def score(a,r,skip=None):
                    scores=[]
                    for u in doms:
                        q=[x for x in cells(a,r,u) if x['parent']!=skip]
                        if endpoint=='strict_fraction':scores.append(sum(x.get('strict',0) for x in q)/sum(x.get('n',0) for x in q))
                        else:scores.append(balance(q))
                    return mean(scores)
                def diff(skip):return score('ordered','pair50',skip)-score(arm,rule,skip)
                parents={x['parent'] for x in cells(arm,rule,doms[0]) if x.get(key) or key=='negative' and x.get('positive')}
                leave=[diff(p) for p in parents]
                sensitivity.append(dict(reference=arm+'_'+rule,domain=group,endpoint=endpoint,parents=len(parents),
                       ordered_minus_reference=diff(None),loo_min=min(leave),loo_max=max(leave)))
    dump('leave_one_parent_out.csv',sensitivity)
    print('verified',len(rows),'rows',len(avg),'groups; two views use same physical records',s['free']['obs_hash'])
    for group in REGIMES:
        for arm,rule in methods:
            q=byid[arm,rule,group]
            print(group,arm,rule,*(round(q[k],5) for k in ('strict','balanced_error','false_pos','false_neg','fp_deep','reported_before','miss','force_N')))
if __name__=='__main__':audit()

