"""Read-only P08 rigid audit, stdlib only: python rigid_summary.py FROZEN/work/p04.

Reports the queue snapshot and scores only manager-accepted jobs whose result and
case-table hashes agree. Raw .npz files and GitHub delivery are not reread here.
The same commands/seeds recur at other times and panels. Counts are descriptive.
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ARMS = {'A': ('original','knees','swing','track','knees_swing','replica'),
        'B': ('original','abduction','early','balance','damp','replica')}
TIMES = (('A',400),('A',800),('A',1200),('B',0),('B',100))
PANELS = ('now','straight','lag30')
COSTS = ('window_front_arm_mm','window_front_share','window_com_peak_mps',
         'peak_mps','post_1s_abs_work_J','post_1s_loaded_slip_mm','end12_deg','end16_deg')

def check(value,msg):
    if not value:
        raise ValueError(msg)

def load(path,sha=None):
    data=path.read_bytes()
    if sha:
        check(hashlib.sha256(data).hexdigest()==sha,'digest '+path.name)
    return json.loads(data)

def identity(i):
    family,ms=TIMES[i%5]
    return family,ms,7911+(i//5)%6,PANELS[i//30]

def audit(root,key,task,source,i):
    family,ms,seed,panel=identity(i)
    r=load(root/key/'result.json',task['result'])
    check(r['id']==key and r['source']==source and r['status']=='complete' and
          not r['blocked'] and r['physical']==r['positions']==320 and r['replicas']==64,'incomplete')
    c=load(root/key/'cases.json',r['files']['cases.json'])
    p=c['plan']
    check(p==r['plan'] and (p['family'],p['offset_ms'],p['seed'],p['panel'])==(family,ms,seed,panel)
          and p['block']==i and tuple(p['arms'])==ARMS[family],'block metadata')
    rows=c['rows']
    check(len(rows)==384 and len(c['comparable'])==len(c['replica_disagrees'])==64,'case count')
    start=320 if family=='A' else 64
    grouped={arm:rows[64*j:64*(j+1)] for j,arm in enumerate(ARMS[family])}
    original=grouped['original']
    noise=grouped['replica']
    clean=[]
    disagree=[]
    for a,b in zip(original,noise):
        diff=any(a[k]!=b[k] for k in ('strict','fall12','full12'))
        disagree.append(diff)
        err=a['replica_xyz_100ms_max_m']
        clean.append(not diff and a['entered'] and err is not None and err<=.001)
    gate=sum(disagree)<=3 and sum(clean)>=61
    check(c['replica_disagrees']==disagree and c['comparable']==clean and r['replica_gate']==gate
          and sum(disagree)==r['replica_disagreements'] and r['valid_pairs']==sum(clean),'replica gate')
    for arm,batch in grouped.items():
        for j,(a,b) in enumerate(zip(original,batch)):
            check(b['arm']==arm and b['world']==start+j and b['fork_tick']==a['fork_tick'],'pair identity')
            check((not b['full16'] or b['full12']) and (not b['strict'] or b['full12']) and
                  (not b['fall_extension'] or (b['full12'] and not b['full16'])),'window sequence')
            if arm in ('original','replica') or (arm=='early' and ms==100):
                check(b['changed_ticks']==0,'unexpected intervention')
        cnt=count(batch,original,clean)
        check(all(cnt[k]==v for k,v in r['counts'][arm].items()),'case counts '+arm)
    return dict(job=key,seed=seed,panel=panel,time=f'{family}+{ms}ms',
                replica_gate=gate,replica_disagreements=sum(disagree),comparable=sum(clean),
                prior_strict_disagreements=r['prior_strict_disagreements'],
                prior_fall_disagreements=r['prior_fall_disagreements'],
                rows=grouped,clean=clean)

def count(batch,base,clean):
    c=Counter({k:sum(x[k] for x in batch) for k in
               ('entered','full12','strict','fall12','settled','full16','fall_extension')})
    c.update(n=len(batch),changed=sum(x['changed_ticks']>0 for x in batch),
             strict12_alive16=sum(x['strict'] and x['full16'] for x in batch),
             lost_after_strict=sum(x['strict'] and not x['full16'] for x in batch))
    for k in ('saved','harmed','saved_clean','harmed_clean','saved16','harmed16','saved_no_action','harmed_no_action'):
        c[k]=0
    for x,a,good in zip(batch,base,clean):
        if x['strict']!=a['strict']:
            side='saved' if x['strict'] else 'harmed'
            c[side]+=1
            if good:
                c[side+'_clean']+=1
            if not x['changed_ticks']:
                c[side+'_no_action']+=1
        if x['full16']!=a['full16']:
            c['saved16' if x['full16'] else 'harmed16']+=1
    c['net_strict']=c['saved']-c['harmed']
    return dict(c)

def combine(blocks,detail=False):
    base=[x for b in blocks for x in b['rows']['original']]
    clean=[x for b in blocks for x in b['clean']]
    out=dict(blocks=len(blocks),panels=sorted({b['panel'] for b in blocks}),
             seeds=sorted({b['seed'] for b in blocks}),n_per_arm=len(base),
             gated_blocks=sum(b['replica_gate'] for b in blocks),comparable=sum(clean),
             disagreements=sum(b['replica_disagreements'] for b in blocks),arms={})
    for arm in blocks[0]['rows'] if blocks else ():
        samples=[x for b in blocks for x in b['rows'][arm]]
        c=count(samples,base,clean)
        if detail and arm!='original':
            c['paired_median_delta']={}
            for key in COSTS:
                vals=[x[key]-a[key] for x,a in zip(samples,base)
                      if x.get(key) is not None and a.get(key) is not None]
                c['paired_median_delta'][key]=dict(n=len(vals),median=median(vals) if vals else None)
        out['arms'][arm]=c
    return out

def report(root):
    q=root/'P08-rigid'
    state=load(q/'status.json')
    plan=load(q/'plan.json',state['registry'])
    check(plan['source']==state['source'] and plan['line']=='rigid' and
          set(plan['rows'])==set(state['tasks']) and len(plan['rows'])==90,'registry drift')
    groups=defaultdict(list)
    issues={}
    live={}
    blocks=[]
    stages=Counter()
    expected=set()
    for key,row in plan['rows'].items():
        i=int(row['command'][-1])
        check(0<=i<90 and i not in expected and row['n']==320 and row['job']==key and Path(key).name==key,'key')
        expected.add(i)
        t=state['tasks'][key]
        stages[t['stage']]+=1
        if t['stage']!='done':
            if t['stage'] in ('failed','blocked'):
                issues[key]=t.get('error',t.get('reason',t['stage']))
            elif t['stage']!='new':
                item=live[key]=dict(stage=t['stage'],started=t.get('started'))
                f=root/key/'live.json'
                if f.exists():
                    item['telemetry']=load(f)
            continue
        try:
            b=audit(root,key,t,plan['source'],i)
            groups[b['time']].append(b)
            blocks.append({k:v for k,v in b.items() if k not in ('rows','clean')})
        except Exception as exc:
            issues[key]=str(exc)
    summaries={}
    for time,batch in groups.items():
        by_seed={str(seed):combine([b for b in batch if b['seed']==seed])
                 for seed in sorted({b['seed'] for b in batch})}
        summaries[time]=dict(all=combine(batch,True),
                replica_gate_only=combine([b for b in batch if b['replica_gate']]),
                by_seed=by_seed,by_panel={p:combine([b for b in batch if b['panel']==p])
                         for p in PANELS if any(b['panel']==p for b in batch)})
    return dict(source=plan['source'],queue_snapshot=state.get('at'),finished=state.get('finished'),
        held=state.get('held'),stages=dict(stages),live=live,issues=issues,
        planned_positions=28800,planned_replicas=5760,accepted_positions=320*len(blocks),
        accepted_replicas=64*len(blocks),delivery_reported_by_queue=state.get('delivered'),
        all_blocks_audited=len(blocks)==90 and not issues,blocks=blocks,by_time=summaries,
        interpretation=[
          'A times from release. B from stop. Repeated seeds, command worlds and timing panels are not independent.',
          'No combined success rate across times or families. Counts include failures before intervention.',
          'Strict = locked 12 s joint success. Full16 = survival alone. Lost after strict counts 12 s successes terminated before 16 s.',
          'Saved/harmed compare paired 12 s strict outcomes. Saved16/harmed16 compare survival, not strict success.',
          'Gate-only requires <=3 disagreements and >=61 comparable pairs in the block. Clean counts use only comparable parents.',
          'Replica or unchanged arms can differ numerically. B+100ms early is a no-op. Rescue without action is not treatment evidence.',
          'Paired medians are intervention minus baseline only where both metrics exist. They are conditional and exploratory.',
          'Only result.json and cases.json checked against local receipts. No raw large archive or Release re-verification here.'])

if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),allow_nan=False,separators=(',',':')))
