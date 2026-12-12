"""Validate the archived scores against the common 33-tick roster and trainer receipts.
Pure standard library. Run inside a checkout with results/terrain_memory/p04.
"""
from pathlib import Path
import csv,json,hashlib,statistics as st,itertools
root=Path(__file__).resolve().parents[3]
dest=root/'results/terrain_memory/p04/transformer'
manifest='ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'
roster='e326a7f449e7391ee09ea4f0bedb4f39f7b18aeec1961e74a6143bc24685c48b'
models=['temporal9','temporal33','leg33','leg33res']
seeds=[7651,7652,7653]
keys=['split','method','seed','rule','parents','branches','valid_ticks','all_parent_mae_N','transition_parent_mae_N',
      'parent_mae_ms','timing_p95_ms','events','censored','positive','within10','within10_confirmed_and_sustained',
      'detected_uncensored','detected_without_sustained','early','late','miss','weight_sha','score_sha']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify(r):
    assert r['positive']==r['within10']+r['miss']+r['early']+r['late']
    assert r['within10_confirmed_and_sustained']<=r['within10']
    assert r['detected_uncensored']==r['positive']-r['miss']
    assert r['detected_without_sustained']<=r['detected_uncensored']
    assert r['positive']+r['censored']==r['events']
def main():
    ref=read(dest/'baseline/summary.json')
    assert ref['manifest']==manifest and ref['roster_sha256']==roster and ref['first_tick']==33
    assert ref['tables']['scores.csv']==sha(dest/'baseline/scores.csv')
    assert ref['evaluator_sha256']==sha(Path(__file__).with_name('transformer_eval.py'))
    data=ref['scores'].copy()
    assert len(data)==54
    assets=read(dest.parent/'delivery.json')['assets']
    index={r['name']:r for r in assets}
    runs=[];sampling={};actors=set()
    for seed,model in itertools.product(seeds,models):
        k=f'FT-{model}-{seed}'
        file=dest/(k+'.json')
        if not file.exists():continue
        r=read(file);name='P04-dev-'+k;assert r['id']==name and r['method']==model and r['seed']==seed
        score=dest/(k+'-scores.json');s=read(score)
        assert r['files']['scores.json']==r['scores_sha256']==sha(score)
        assert r['files']['weights.pt']==r['checkpoint'] and r['files']['resume.pt']==r['resume_sha256']
        assert r['final_parameters']!=r['initial_sha256'] and r['final_parameters'] not in actors
        actors.add(r['final_parameters'])
        assert r['training_complete'] and r['evaluation_complete'] and r['roundtrip'] and r['ok']
        assert (r['train_n'],r['transition_n'],r['optimizer_steps'],r['batch'],r['windows'])==(546974,232379,3072,2048,6291456)
        assert len(set(r['train_parents']))==15 and r['manifest']==s['manifest']==manifest
        assert s['first_tick']==33 and s['roster_sha256']==roster and s['scorer_sha']==ref['evaluator_sha256']
        assert r['sample_sha256']==sampling.setdefault(seed,r['sample_sha256'])
        assert all(s['tables'][a]==r['files'][a] for a in s['tables'])
        a=index.get(name+'-0000.tar')
        if a:assert a['source']==r['source'] and a['state']=='uploaded'
        runs.append(dict(name=k,seed=seed,model=model,asset_id=a['id'] if a else None,source=r['source'],
            weights=r['checkpoint'],resume=r['resume_sha256'],samples=r['sample_sha256'],receipt=sha(file),
            optimizer_steps=r['optimizer_steps'],seconds=r['elapsed_s'],peak_mib=r['peak_allocated_mib']))
        for split in ['validation','stress']:
            z=s[split]
            for rule in ('median','lower_q10'):
                row=dict(split=split,method=model,seed=seed,rule=rule,parents=z['parents'],branches=z['branches'],
                    valid_ticks=z['valid_ticks'],all_parent_mae_N=z['windows']['all']['parent_mae_N'],
                    transition_parent_mae_N=z['windows']['transition']['parent_mae_N'],
                    weight_sha=r['checkpoint'],score_sha=r['scores_sha256'],**z['events'][rule])
                for key in ('parents','branches','valid_ticks','events','positive','censored'):
                    assert row[key]==next(a[key] for a in ref['scores'] if a['split']==split)
                data.append(row)
    assert len(set(sampling.values()))==len(sampling)
    for row in data:verify(row)
    with (dest/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore',lineterminator='\n')
        w.writeheader();w.writerows(data)
    lines=['# 力觉同窗比较','',f"正式 Transformer 已结算 {len(runs)}/12，已核对应 GitHub 原件 {sum(bool(r['asset_id']) for r in runs)}/12。输入截至上一拍，命令截至更早一拍。统一从第 33 拍开始，保留 198 条轨迹和 329 个首两次换支事件。旧小网络与新模型的训练预算不同。",'',
      '表中三种子结果按 7651、7652、7653 排列，力误差为已有种子的按父均值再平均。空位表示该种子尚未结算。命中要求承重申报时刻落在真值前后 10 ms 内，严格命中还要求真值已经出现且报告时仍满足 40 ms 连续承重。未持续统计所有可判的已报告事件。没有足够观察的真阴性，不能从中估计缺触地时的总体误报率。','']
    for split,label in [('validation','R1 留出验证，6 父，171 个可判阳性，5 个删失'),('stress','R2 开发压力集，11 父，150 个可判阳性，3 个删失')]:
        for rule,title in [('median','中位数'),('lower_q10','10% 分位数')]:
            lines+=['## '+label+'，'+title,'','| 模型 | 全段 MAE / N | 切换 MAE / N | ±10 ms 命中 | 严格命中 | 报告时未持续 | 漏报 |','|---|---:|---:|---:|---:|---:|---:|']
            for method in ['pd1','pd9','privileged_grf1','now','history','residual_now','residual']+models:
                a={r['seed']:r for r in data if (r['split'],r['rule'],r['method'])==(split,rule,method)}
                if not a:continue
                def series(field):
                    return str(a[None][field]) if None in a else ' / '.join(str(a[seed][field]) if seed in a else '—' for seed in seeds)
                values=[method]+[f"{st.mean(r[k] for r in a.values()):.3f}" for k in ('all_parent_mae_N','transition_parent_mae_N')]
                values.extend(series(k) for k in ('within10','within10_confirmed_and_sustained','detected_without_sustained','miss'))
                lines.append('| '+' | '.join(values)+' |')
            lines.append('')
    lines+=['[逐种子对比](comparison.csv) · [权重与恢复点摘要](identities.json) · [GitHub 原件 ID 与链接](../delivery.json) · [评分代码](../../../../scripts/p04/transformers/transformer_eval.py)']
    (dest/'README.md').write_bytes(('\n'.join(lines)+'\n').encode())
    (dest/'identities.json').write_bytes((json.dumps(dict(roster=roster,manifest=manifest,runs=runs,comparison_sha256=sha(dest/'comparison.csv')),indent=2)+'\n').encode())
    print(len(runs),'FT runs;',len(data),'rows;',sum(bool(r['asset_id']) for r in runs),'assets')
if __name__=='__main__':main()
