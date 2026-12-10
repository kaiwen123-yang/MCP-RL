"""Describe the observed opportunity in a common 4-parent complete block; no policy fit."""
from collections import defaultdict
from statistics import fmean
from pathlib import Path
import json,itertools

R = Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next")
S = Path("docs/research/20261210-s1-review/segment_decomposition.json")
H = ('loaded','fresh')


def compute():
    src = json.loads((R/'b1-outcomes.json').read_text())['rows']
    old = {(a['id'],a['history'],a['mode']):a for a in json.loads(S.read_text())['rows']}
    costs = defaultdict(dict)
    for v in src:
        k,h = v['job'].replace('next-b1-timed','rv3-value'),v['history']
        q,p = (old[k,h,i] for i in (0,1))
        if not (q['success'] and p['success'] and v['new']['success'] and h not in costs[k]
                and abs(q['work_J']-v['old']['work_J']) < .0005):
            raise ValueError(k)
        costs[k][h] = {'old_quick':q['work_J'],'timed':v['new']['work_J'],'old_protect':p['work_J']}
    if len(costs)!=4 or any(set(c)!=set(H) for c in costs.values()):
        raise ValueError('incomplete')
    rows = []
    for k,c in costs.items():
        r = dict(parent=k,material=k.split('-')[2],work_J=c)
        dl,df = (c[h]['timed']-c[h]['old_quick'] for h in H)
        r.update(delta_loaded_J=dl,delta_fresh_J=df,interaction_J=dl-df,switch=dl*df<0)
        for name, actions in [('two',('old_quick','timed')),('three',tuple(c['loaded']))]:
            avg = {a:fmean(c[h][a] for h in H) for a in actions}
            blind = min(avg.values())
            best = fmean(min(c[h][a] for a in actions) for h in H)
            rule = (c['loaded']['old_quick']+c['fresh']['timed'])/2
            r[name] = dict(cheapest_fixed=min(avg,key=avg.get),fixed_J=blind,
                           hindsight_J=best,rule_J=rule,gain_pct=100*(1-best/blind),
                           rule_gain_pct=100*(1-rule/blind))
        rows.append(r)
    def summary(rs):
        out = dict(n=len(rs),switches=sum(r['switch'] for r in rs))
        for name in ('two','three'):
            for key in ('gain_pct','rule_gain_pct','fixed_J','hindsight_J'):
                out[name+'_'+key] = fmean(r[name][key] for r in rs)
        for key in ('delta_loaded_J','delta_fresh_J','interaction_J'):
            out[key] = fmean(r[key] for r in rs)
        return out
    materials = {m:summary([r for r in rows if r['material']==m]) for m in sorted({r['material'] for r in rows})}
    mean = {k:fmean(r[k] for r in materials.values()) for k in summary(rows) if k not in ('n','switches')}
    return dict(ok=True,scope='Paired descriptive hindsight per parent, equal histories. Mixed versions. '
                'Only successful common actions. Neither validation nor a bound on new actions.',
                parents=summary(rows),by_material=materials,material_mean=mean,rows=rows)


if __name__ == '__main__':
    print(json.dumps(compute(),indent=2,allow_nan=False))
