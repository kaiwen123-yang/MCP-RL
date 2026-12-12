"""Local presentation tables. Does not connect to the server."""
import json,csv
from pathlib import Path
out=Path(__file__).resolve().parent
x=json.loads((out/'paired.json').read_text(encoding='utf-8-sig'))
def write(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as fp:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        wr=csv.DictWriter(fp,fieldnames=keys)
        wr.writeheader();wr.writerows(rows)
write('逐种子单足误差.csv',x['point_parent_mean'])
write('换支事件分层.csv',x['event_totals'])
write('5kHz确认时点回查.csv',x['raw_dwell_5khz'])
write('按父配对.csv',[dict(split=k.split('/')[0],window=k.split('/')[1],metric=k.split('/')[2],
     contrast=k.split('/')[3],delta=r['delta'],seed_7651=r['seed_delta'][0],seed_7652=r['seed_delta'][1],
     seed_7653=r['seed_delta'][2],parent_low=r['parent_interval'][0],parent_high=r['parent_interval'][1],
     crossed_low=r['crossed_interval'][0],crossed_high=r['crossed_interval'][1],
     n_negative=r['negative_parents'],n_positive=r['positive_parents'],
     loo_min=r['loo_min'],loo_max=r['loo_max'])for k,r in x['paired_intervals'].items()])
write('同事件配对.csv',[dict(split=r['dataset'],contrast=r['comparison'],**a) for r in x['event_pairs']for a in r['rows']])
write('时长与控制分支.csv',x['stress_branches'])
