"""Summarize the registered offline readouts at the end of X5, with checks against the D57 bindings.
Run snapshot.py and verify_closed.py first. No models are fitted and no threshold is tuned here.
"""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
import json, csv, io

ROOT=Path(__file__).resolve().parents[2]/'results/terrain_memory/p05'
def read(p):return json.loads(p.read_bytes())
def table(name,rows):
    with (ROOT/name).open('w',encoding='utf-8',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def records(prefix):
    return [read(f)for f in sorted((ROOT/'receipts').glob(prefix+'-*.json'))]
def main():
    checked=read(ROOT/'verified.json')
    jobs=read(ROOT/'snapshot.json')['jobs']
    arms=('base','clock','wide','both')
    seeds=(7661,7662,7663)
    rules=('pair50','pair90','median','lower_q10','delay6','persist6')
    tests=records('test');cross=records('cross')
    assert len(tests)==12 and len(cross)==42
    assert len({r['input_digest'] for r in tests})==1
    assert {(r['arm'],r['seed'])for r in tests}=={(a,b)for a in arms for b in seeds}
    for seed in seeds:
        cfg={a:jobs[f'P04-dev-X5-fit-{a}-{seed}']['cfg']for a in arms}
        for key in ('grid_sha','driver_sha','initial','baseline_sha'):
            assert len({v[key] for v in cfg.values()})==1
        for key in ('streams_sha','views_sha'):
            assert cfg['base'][key]==cfg['clock'][key]!=cfg['wide'][key]==cfg['both'][key]
    test_rows=[]
    for r in tests:
        a=r['arm'];s=r['seed']
        assert r['ok'] and r['cases']==len(r['scores'])==19 and checked['models'][f'{a}-{s}']==r['checkpoint']
        for domain,obj in r['scores'].items():
            for rule in rules:
                v=obj['rules'][rule]
                assert (v['n'],v['censored'],v['n_neg'],v['n_pos'])==(150,3,96,106)
                test_rows.append(dict(arm=a,seed=s,domain=domain,rule=rule,force_mae_N=obj['pressure']['force'],
                    brier10=obj['pressure']['brier10'],**{k:v[k] for k in
                    ('strict','reported_before','late10','miss','not_sustained','false_pos','deep_fp','false_neg','balanced_error')}))
    table('test-19.csv',test_rows)
    aggregate=defaultdict(Counter);models=defaultdict(set);sources=defaultdict(set);paired={}
    for r in cross:
        a=r['arm'];s=r['seed'];block=r['block']
        assert r['ok'] and r['planned']==96 and r['observed']==[92,92,96][block]
        if a in arms:assert checked['models'][f'{a}-{s}']==r['weight']
        models[a,s].add(r['weight']);sources[block].add(r['inputs'])
        for v in csv.DictReader(io.StringIO(r['summary'].lstrip('\ufeff'))):
            key=(a,s,v['domain'],v['rule'])
            fields={k:int(v[k])for k in ('registered','positive','excluded_or_no_truth','strict','before','late','miss')}
            aggregate[key].update(fields)
            if v['rule']=='pd9':
                assert paired.setdefault((block,v['domain'],v['tier']),fields)==fields
    assert len(models)==14 and all(len(v)==1 for v in models.values())
    assert set(sources)=={0,1,2} and all(len(v)==1 for v in sources.values())
    entries=[]
    for (arm,seed,domain,rule),c in sorted(aggregate.items()):
        assert c['registered']==c['positive']==560 and not c['excluded_or_no_truth']
        entries.append(dict(arm=arm,seed=seed,domain=domain,rule=rule,**c))
    assert len(entries)==14*4*7
    table('cross-560.csv',entries)
    domains=['clean','lag6','gap12','mixed5']
    def avg(a,d,k='pair50',field='strict'):
        return mean(aggregate[a,s,d,k][field]for s in seeds)
    def requested(a,d,k='pair50'):
        return [avg(a,v,k)for v in d]
    arows=[]
    for name in arms:
        for rule in rules:
            for view in domains:
                arows.append(dict(arm=name,domain=view,rule=rule,**{f'seed_{s}':aggregate[name,s,view,rule]['strict']for s in seeds},
                        **{f'mean_{field}':round(avg(name,view,rule,field),6)for field in ('strict','before','late','miss')}))
    table('cross-means.csv',arows)
    def fmt(title,items):
        return '| '+title+' | '+' | '.join(f'{v:.1f}' for v in items)+' |'
    def grid():
        return ['| 估力与读法 | 正常 | 固定增加 12 ms | 突发连续丢包 | 五倍联合压力 |',
                '|---|---:|---:|---:|']
    names=['基础','加入时序监督','扩大随机化','时序监督与扩大随机化']
    doc=['# 12 个大型估力模型的最终读数','',
         '三种子均已完成，12 个模型共 100,663,296 次有放回训练窗口抽样。每个模型完成 19 种观测条件的评测。各批从相同仿真原件重放，输入及标签哈希已逐批复核。另将本次 12 个模型与上轮两个权重分三批做交叉回放，共 42 项。各项都已结案。','',
         '**控制权限。** 新模型只在已产生的轨迹上估计受力和报告时刻。不同读法均不改变已执行的动作。原生 280 条闭环使用解析 PD9 或既有 65 拍学生，不能据回放宣称大模型提高了行走成功率。','',
         '## 同轨迹、同门槛，表现随观测条件改变','',
         '每列固定 560 个已经确认的事件，来自 70 个有效初态、两种估力来源和两种禁步时长，每条只看前两次交接。每个模型先汇总三个物理批次，再按训练种子等权。重复事件高度相关，均值中的小数不代表额外的物理事件。严格命中要求由原落脚身份确认真实承重后 0 至 10 ms 报告，且报告时仍连续满足 40 ms 承重。PD9 用同包均值，网络以预设联合概率 0.5 为主读法。','']
    doc+=grid()+[fmt('九拍解析 PD9',requested('base',domains,'pd9'))]
    doc.extend(fmt(n,requested(a,domains))for n,a in zip(names,arms))
    doc+=['','固定延迟使解析组报晚的事件从 77 增至 536。基础网络在干净信号下本来就平均早报 390 次，固定延迟恰好能抵消一部分早报。五倍组合同时含噪声、漂移、可变延迟和丢包，不能当作单个因素的因果效应。','',
          '在强联合干扰下，扩大随机化组三个种子的严格命中分别为 394、372、376，对应基础组 308、316、295。扩大随机化组平均早报 109.3 次，同时加时序监督后为 44.7 次，但晚报从 70 次升到 141.7 次。只按严格命中排序会遗漏这种交换。','',
          '## 额外延时对照','',
          '四个连续控制点都越过 0.5 才报告，至少多等 6 ms。该规则在干净信号下有效，已带固定延迟的输入则损失明显。仅增加 6 ms 等待的对照和每个种子见逐行表。','']
    doc+=grid()+[fmt(n,requested(a,domains,'persist6'))for n,a in zip(names,arms)]
    doc+=['','## 旧压力轨迹和困难窗口','',
          '每种子先平均同一扰动的两次读数，再对种子等权。R2 只有 150 个可判阳性和 3 个删失，没有可靠阴性分母。P1 由 96 个困难阴性和 106 个困难阳性算场景等权平衡错误。P1 专门筛选过，不能外推自然误报率。','',
          '| 观测 | 模型 | 单足误差 N | R2 严格 /150 | 报早 /150 | 报晚 /150 | P1 平衡错误 | 深卸载误认 /31 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for label,prefix in [('正常','clean'),('三倍联合','mixed3'),('五倍联合','mixed5')]:
        for a,n in zip(arms,names):
            part=[v for v in test_rows if v['arm']==a and v['domain'].startswith(prefix) and v['rule']=='pair50']
            assert len(part)==(3 if prefix=='clean'else 6)
            def val(key):return mean(y[key] for y in part)
            doc.append(f"| {label} | {n} | {val('force_mae_N'):.3f} | {val('strict'):.1f} | {val('reported_before'):.1f} | {val('late10'):.1f} | {val('balanced_error'):.2%} | {val('deep_fp'):.1f} |")
    doc+=['','下一步建议把数据包年龄作为显式输入，在同一放行状态下比较固定等待、按包龄调整的等待和解析回退，另外保留只用简单规则的强对照。先在新的独立场景验证，再考虑闭环接管。','',
          '[19 视图逐种子明细](test-19.csv) · [交叉回放原计数](cross-560.csv) · [回放三种子对照](cross-means.csv) · [文件复核](verified.json) · [计算程序](../../../scripts/p05/closeout.py) · [物理闭环总结](https://github.com/kaiwen123-yang/MCP-RL/tree/p04-dev-20261212/results/terrain_memory/p04/xdr)']
    (ROOT/'force-final.md').write_bytes(('\n'.join(doc)+'\n').encode('utf8'))
    print(len(test_rows),len(entries),len(arows))
if __name__=='__main__':main()
