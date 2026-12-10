"""Compare closed 70 ms pairs to the frozen 90 ms archive and the old quick trajectory."""
from collections import defaultdict
from statistics import fmean
from pathlib import Path
import json
import numpy as np
from p01.protocol import ROOT, R, check, read, sha, require, CFG
from p02.common import JOBS

RUN='079d3e18ee6d42ec64aa10de58b9f15acb38ab04'
LIVE=ROOT.parent/'MCP-RL-p01-runtime/work/w63/jobs'


def series(path):
    return np.concatenate([np.load(p,allow_pickle=False)['signal'] for p in sorted(path.glob('actuation-*.npz'))])


def main():
    parents=[]
    for key,group in check()['cases'].items():
        work=LIVE/key
        old=JOBS/group['parent']
        original=read(work/'acquisition.json')
        require(original['source_commit']==RUN and original['protocol_sha256']==sha(CFG),'runtime')
        pair=read(work/'pair-0.json')
        ref=read(R/(group['parent'].replace('rv3-value','b1-timed')+'.json'))
        rows=[]
        for b in pair['branches']:
            history=b['history']
            a=next(item for item in ref['branches'] if item['history']==history)
            folder=work/(history+'-0')
            source=old/folder.name
            require(b['mode']==0 and b['accepted'] and b['result_sha256']==sha(folder/'result.json')
                and b['split_sha256']==sha(work/'split.json') and b['public_digest']==a['source_public'],'unpaired result')
            events=read(folder/'result.json')['events']
            prior=a['prior_transfer']
            actual=next(e for e in events if e['event']=='support_commit' and abs(e['t']-prior['t'])<1e-8)
            require(actual['pair']==prior['pair'] and abs(actual['action'][3]-.07)<1e-9,'committed timing')
            with np.load(folder/'trajectory.npz') as z, np.load(source/'trajectory.npz') as o:
                same=bool(np.array_equal(z['control'][:,:110],o['control'][:,:110]))
            rows.append(dict(history=history,matched_70_and_90_commit_s=actual['t'],pair=actual['pair'],
                duration_ms=[1000*actual['action'][3],1000*prior['new_s']],
                confirmed_70_s=round(b['onset_s']*5000+200)/5000,query_samples=b['native_samples'],
                hard_rows=b['hard_rows']['rows']+b['common_hard_rows']['rows'],
                bad_ticks=b['hard_rows']['bad_ticks']+b['common_hard_rows']['bad_ticks'],
                work_70_J=b['work_J'],work_90_archive_J=a['work_J'],delta_90_minus_70_J=a['work_J']-b['work_J'],
                old_quick_max_abs_work_difference_J=abs(a['prior_full_work_J']-b['work_J']),
                same_old_quick_500Hz_except_latency=same,
                same_old_quick_5kHz_actuation=bool(np.array_equal(series(folder),series(source))),
                home_error_mm=b['home_error_m']*1000,first_stable_return_s=b['gait']['first_stable_relative_s'],
                new_result_sha256=b['result_sha256'],prior_quick_trace_sha256=sha(source/'trajectory.npz'),
                new_trace_sha256=sha(folder/'trajectory.npz'),archived_90_result_sha256=a['result_sha256']))
        require([r['history'] for r in rows]==['loaded','fresh'],'pair')
        x,y=[r['delta_90_minus_70_J'] for r in rows]
        costs=np.array([[r['work_70_J'],r['work_90_archive_J']] for r in rows])
        parents.append(dict(job=key,material=original['material'],pair_sha256=sha(work/'pair-0.json'),
             fork_s=read(work/'split.json')['fork_s'],archive_source=ref['source'],rows=rows,
             switched=x*y<0,interaction_J=x-y,
             hindsight_pct=100*(1-costs.min(1).sum()/costs.sum(0).min())))
    by_material=defaultdict(list)
    for a in parents:
        by_material[a['material']].append(a['hindsight_pct'])
    flat=[r for a in parents for r in a['rows']]
    summary=dict(accepted_70=len(flat),registered_P01=22,unique_parents=len(parents),
        old_control_equal=sum(r['same_old_quick_500Hz_except_latency'] for r in flat),
        old_actuation_equal=sum(r['same_old_quick_5kHz_actuation'] for r in flat),
        task_window_rows=sum(r['hard_rows'] for r in flat),bad_ticks=sum(r['bad_ticks'] for r in flat),
        mean70_J=fmean(r['work_70_J'] for r in flat),mean90_J=fmean(r['work_90_archive_J'] for r in flat),
        delta_by_history_J={h:fmean(r['delta_90_minus_70_J'] for r in flat if r['history']==h) for h in ('loaded','fresh')},
        switches=sum(a['switched'] for a in parents),material_equal_hindsight_pct=fmean(fmean(group) for group in by_material.values()))
    out=ROOT/'results/terrain_memory/p01'/RUN[:12]/'timing-pairs.json'
    data=dict(runtime=RUN,protocol_sha256=sha(CFG),analysis_sha256=sha(Path(__file__)),summary=summary,parents=parents,
              scope='Mode 0 only. 90 ms is an archived version. Control and actuation equality compare post-fork samples. Common rows count per route. Hindsight under privileged labels on selected development parents is not deployed savings.')
    out.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print(summary)


if __name__=='__main__':
    main()
