"""Read completed R9 receipts, compare the two evaluation periods and cross-check the frozen summary."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .common import PUB, ROOT, read, sha, check
from . import r9 as p
from .r9_forecast import REV
from .r9_trace_audit import BASE, FULL


def check_closeout():
    root = p.ct.root(REV)
    d = root / p.LABEL
    finished = read(d / 'complete.json')
    status = read(d / 'status.json')
    tasks = status['tasks']
    rows, seal = p.load()
    check(finished['results'] == sha(d / 'status.json')
          and finished['source'] == status['source'] == REV
          and finished['registry'] == status['registry'] == seal, 'completion identity')
    check(finished['phase'] == 'complete' and finished['finished'] and not finished['active']
          and not finished['issues'] and not finished['upload_issues']
          and not finished['awaiting_upload'] and not finished['holds'], 'open items')
    sent = Counter()
    for line in (d / 'controller.log').read_text().splitlines():
        s = line.split()
        if len(s) >= 3 and s[1] == 'submitted' and s[2].startswith(p.PREFIX):
            sent[s[2]] += 1
    check(set(sent) == set(tasks) == set(rows) and max(sent.values()) == 1, 'task ledger')
    assets = []
    times = []
    counts = Counter()
    physical = Counter()
    panel = defaultdict(list)
    branch_counts = Counter()
    for k,t in tasks.items():
        args = rows[k]['args']
        check(t['stage']=='done' and not t['blocked'], 'unsettled task '+k)
        doc = p.ct.verified(REV,p.LABEL,k)
        counts[args[0]] += 1
        physical[args[0]] += t['physical']
        proof = read(PUB / 'complete' / (k+'.json'))['assets']
        check([a['id'] for a in proof] == t['assets'] and len(proof)==1,'receipt '+k)
        for a in proof:
            check(a['state']=='uploaded' and a['source']==REV and a['rid']==505072704
                  and t['bytes']==a['size'],'asset binding '+k)
            assets.append([a['id'],a['name'],a['size'],'sha256:'+a['sha256']])
            times.append(a['at'])
        if args[0] in ('tree','validation'):
            for g in doc['groups']:
                branch_counts[str(g['physical'])] += 1
        if args[0] in p.sim.MAIN:
            check(doc['entered'] and doc['learned'],'missing final comparison '+k)
            for g in doc['groups']:
                name = args[0]+'_'+str(g['mission']['speed'])
                arm = {z['variant']:z for z in g['rows']}
                check(len(arm)==17 and len(set(r['input_sha'] for r in arm.values()))==1,'pairing')
                panel[name].append((doc['parent'],arm))
    check(len(set(a[0]for a in assets)) == len(assets) == finished['published'] == len(rows),'count')
    check(sum(physical.values())==finished['physics_positions'],'physical total')
    manifest=hashlib.sha256(json.dumps(sorted(assets),separators=(',',':')).encode()).hexdigest()
    check(manifest=='824ef9edd3f5fc31247ebf312dbf7b1a158cc934ecd2f52d496fed826029a8fa',
          'different from independent GitHub uploaded-assets enumeration on Jan 2')
    summary=p.ct.verified(REV,p.LABEL,p.END)
    proof=dict(source=REV,receipt=finished,manifest_sha256=manifest,uploaded_bytes=sum(a[2]for a in assets),
               source_entries=summary['new_entries'],formal=summary['formal'],submissions=sum(sent.values()),
               unique_jobs=len(sent),last_calculation=max(t['ended']for t in tasks.values()),last_asset=max(times),
               counts_by_task=dict(counts),physical=dict(physical),branches_per_assigned_condition=dict(branch_counts),
               planned=sum(r['positions']for r in rows.values()),actual=sum(physical.values()))
    return proof, summary, panel


def tables(out):
    audit = read(out/'effects.json')
    prefix = read(ROOT/'docs/research/20270101-r9/effects.json')
    proof, summary, panels = check_closeout()
    check(audit['version']==REV==prefix['version'] and audit['current_tasks']=={'done':890},'wrong checkpoint')
    stats=[]
    for name,records in panels.items():
        tag,speed=name.split('_')
        table=summary['groups'][tag]['tables']['all' if tag=='joint' else speed]
        check(table['conditions']==len(records)==audit['tables'][name]['conditions'],'coverage')
        for period in ('full','before_wait','after_wait'):
            batch=[(i,u)for i,u in records if period=='full' or (i<BASE[tag])==(period=='before_wait')]
            if not batch:continue
            for arm in sorted(batch[0][1]):
                values=[u[arm]for i,u in batch]
                by_parent=defaultdict(list)
                for i,u in batch:
                    by_parent[i].append(int(u[FULL]['qualified'])-int(u[arm]['qualified']))
                delta=p.j8.interval([sum(v)/len(v) for _,v in sorted(by_parent.items())])
                metrics={k:sum(int(v[k]) for v in values)for k in
                         ('completed','qualified','qualified_in_time','low_slip','all_pass','return_limit','rl_zero','rr_zero')}
                gain=sum(v.count(1)for v in by_parent.values())
                loss=sum(v.count(-1)for v in by_parent.values())
                if period=='full':
                    check(all(table['scores'][arm][k]==n for k,n in metrics.items()), 'summary disagreement')
                    if arm!=FULL:
                        saved=table['paired'][FULL+'-'+arm]
                        check(saved['gains']==gain and saved['damage']==loss,'published paired counts')
                    for label,tests in table['contrasts'].items():
                        for key in ('qualified','all_pass'):
                            check(abs(tests[key]['mean']-audit['tables'][name]['factorial'][label][key]['mean'])<1.e-10,'factorial')
                if period!='after_wait':
                    saved=(audit if period=='full' else prefix)['tables'][name]['arms'][arm]
                    check(all(saved[k]==n for k,n in metrics.items()) and
                          (saved['gains'],saved['losses'])==(gain,loss),'independent readout disagreement')
                stats.append(dict(panel=name,period=period,arm=arm,parents=len(by_parent),conditions=len(batch),
                                  **metrics,full_gain=gain,full_loss=loss,delta_pp=round(100*delta['mean'],5),
                                  low_pp=round(100*delta['limits'][0],5),high_pp=round(100*delta['limits'][1],5)))
    checkpoint=proof['receipt']['at']
    check(audit['snapshot']==checkpoint,'different closeout')
    with (out/'paired.csv').open('x',newline='')as f:
        sink=csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator='\n')
        sink.writeheader()
        sink.writerows(stats)
    with (out/'proof.json').open('x') as f:
        json.dump(proof,f,ensure_ascii=False,sort_keys=True,indent=1)
        f.write('\n')
    print(len(stats),'records',proof['unique_jobs'],'unique submissions',proof['actual'],'positions')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,help='Output of p14.r9_trace_audit on the complete trial')
    tables(parser.parse_args().folder)
