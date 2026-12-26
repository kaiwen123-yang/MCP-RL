"""Read-only closeout view for the three tmux runs in the contact round.
Use the development checkout after sourcing scripts/p14/env.sh.
"""
from .common import *
from collections import Counter
from pathlib import Path
import argparse,importlib
REVS={"g3":"fa0700504b9b33acc7e13f241e946f06281bfb44",
      "w2":"875877a5ea7a14d5138a6c47ecf9d6e350797fb0",
      "w3":"94743c64cb31c71b538933adddd8152b882a3191"}
def status(lane):
    rev=REVS[lane];name='P14'+lane.upper()
    module=importlib.import_module('p14.'+lane)
    w=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04';d=w/name
    # status.json is atomically replaced. 'latest' may belong to a later polling interval.
    doc=read(d/'status.json');boundary=read(d/'boundary.json');live=read(d/'latest.json')
    jobs=doc['tasks'];planned,seal=module.load()
    check(boundary['registry']==doc['registry']==seal and doc['source']==boundary['source']==rev==live['source'],'version')
    check(doc['deadline']is None and not doc['kill_on_conversation_end']and not doc['wall_deadline_enabled'],'run settings')
    check(set(jobs)==set(planned),'scope')
    failed={};group={};queued=0;posted=0;phys=0;total=0;collected=0
    for k,t in jobs.items():
        phase=planned[k]['args'][0];stage=t['stage']
        group.setdefault(phase,Counter())[stage]+=1
        if stage in ('blocked','error'):failed[k]=t.get('reason',stage)
        if t.get('assets'):posted+=1
        elif t.get('result'):queued+=t['output_bytes']
        total+=planned[k]['positions'];phys+=t.get('physical')or 0
        if stage=='done':collected+=planned[k]['positions']
    closed=(d/'complete.json').is_file()
    if closed and doc['finished']:
        check(read(d/'complete.json')['results']==sha(d/'status.json'),'completion digest')
    done=bool(closed and doc['finished'] and posted==len(jobs) and not failed and live['phase']=='complete')
    return dict(lane=name,snapshot=doc['at'],phase=live['phase'],source=rev,total=len(jobs),counts=dict(Counter(r['stage']for r in jobs.values())),
      by_phase={k:dict(v)for k,v in group.items()},positions=total,settled_positions=collected,
      physical=phys,registered_release_jobs=posted,backlog_MiB=round(queued/1048576,1),issues=failed,
      upload_issues=live['upload_issues'],holds=live['holds'],ready_for_review=done,summary_job=module.END,
      release='https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-'+rev[:12])
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json',action='store_true');args=parser.parse_args()
    rows=[status(k)for k in REVS]
    if args.json:print(json.dumps(rows,indent=2,ensure_ascii=False));return
    for a in rows:
        print(a['lane'],a['snapshot'],a['phase'],'ready='+str(a['ready_for_review']),
             'jobs=%s/%s'%(a['counts'].get('done',0),a['total']),
             'physics=%s/%s'%(a['physical'],a['positions']),
             'published=%s/%s'%(a['registered_release_jobs'],a['total']),
             'pending_MiB='+str(a['backlog_MiB']))
        print(' ',a['by_phase'])
        for key in ('issues','holds','upload_issues'):
            if a[key]:print(key,a[key])
        print(' ',a['release'])
if __name__=='__main__':main()
