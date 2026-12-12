"""Cross-check P04 medium training/panel identities. Local output is a small table."""
from pathlib import Path
import csv,json,hashlib,statistics as st
BASE=Path(__file__).resolve().parents[3]/'results/terrain_memory/p04'
ROOT=BASE/'medium'
MANIFEST='ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'
ROSTER='63cca1e312c1f122051a59d8117cd77e2d0f7dfe14c516e4b2440db873dc289b'
SEEDS=(7651,7652,7653)
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assets={r['name']:r for r in read(BASE/'delivery.json')['assets']}
    samples={};trained={};models=[];scores=[];reference=[]
    for seed in SEEDS:
        for name in ('student','teacher','distill'):
            k='MF-'+name+'-'+str(seed);f=ROOT/(k+'.json')
            if not f.is_file():continue
            r=read(f)
            path=ROOT/(k+'-scores.json')
            assert r['id']=='P04-dev-'+k and r['method']==name and r['seed']==seed
            assert r['ok'] and r['training_complete'] and r['roundtrip'] and r['evaluation_complete']
            assert r['steps']==r['optimizer_steps']==4096 and r['windows']==4096*2048
            assert r['history']==65 and r['train_n']==545534 and r['transition_n']==232189
            assert r['manifest']==MANIFEST and r['initial_sha256']!=r['final_parameters']
            assert r['files']['weights.pt']==r['checkpoint'] and r['files']['resume.pt']==r['resume_sha256']
            assert r['sample_sha256']==samples.setdefault(seed,r['sample_sha256'])
            assert r['scores_sha256']==digest(path)
            s=read(path)
            assert s['weight_sha']==r['checkpoint'] and s['roster_sha256']==ROSTER and s['first_tick']==65
            if name=='distill':
                assert r['teacher']['sha256']==trained['teacher',seed]['checkpoint']
                assert r['teacher']['scope']=='train only' and r['teacher']['rows']==545534
                assert r['initial_sha256']==trained['student',seed]['initial_sha256']
            trained[name,seed]=r
            a=assets.get(r['id']+'-0000.tar')
            if a:assert a['source']==r['source'] and a['state']=='uploaded'
            models.append(dict(method=name,seed=seed,parameters=r['parameters'],seconds=r['elapsed_s'],
                  peak_mib=r['peak_allocated_mib'],weight=r['checkpoint'],resume=r['resume_sha256'],
                  receipt_sha256=digest(f),asset_id=a['id'] if a else None,features=r['sample_sha256']))
            for split in ('validation','stress'):
                z=s[split]
                assert (z['parents'],z['branches'],z['valid_ticks'])==((6,110,244281) if split=='validation' else (11,88,217574))
                for rule in ('median','lower_q10'):
                    e=z['events'][rule]
                    assert e['positive']==e['miss']+e['within10']+e['early']+e['late']
                    assert e['positive']==(171 if split=='validation' else 150)
                    assert e['censored']==(5 if split=='validation' else 3)
                    scores.append(dict(method=name,seed=seed,split=split,rule=rule,
                        force=z['windows']['all']['parent_mae_N'],transition=z['windows']['transition']['parent_mae_N'],
                        **{k:e[k] for k in ('positive','within10','within10_confirmed_and_sustained','detected_without_sustained',
                                          'within10_before_truth','early','late','miss','parent_mae_ms','timing_p95_ms')}))
    assert len({r['weight'] for r in models})==len(models) and len(set(samples.values()))==len(samples)
    same={}
    for batch in ('reference','student','teacher','distill'):
        stem='MFpanel-'+batch+'-'
        f=ROOT/(stem+'summary.json')
        if not f.exists():continue
        s=read(f)
        assert s['ok'] and s['roster_sha']==ROSTER and s['P1_branches']==64 and s['P1_candidates']==549
        for key in ('P1_truth_sha','P1_branches_sha'):assert same.setdefault(key,s[key])==s[key]
        assert read(ROOT/(stem+'receipt.json'))['sha256']==digest(f)
        for x in s['per_seed']:
            if batch!='reference':
                assert (x['method'],x['seed']) in trained
                for split,tag in [('validation','r1'),('stress','r2')]:
                    a,=[r for r in scores if r['method']==x['method'] and r['seed']==x['seed'] and r['rule']==x['rule'] and r['split']==split]
                    assert x[tag+'_parent_median_mae_N']==a['force']
                    for k in ['within10','within10_confirmed_and_sustained','detected_without_sustained','miss']:assert x[tag+'_'+k]==a[k]
            reference.append(x)
    for rows,name in [(models,'identities'),(scores,'scores'),(reference,'paired')]:
        if not rows:continue
        with (ROOT/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader();w.writerows(rows)
    text=['# 65 拍因果估力和配对蒸馏','',
          f'已核 {len(models)}/9 份训练与同票评测，{sum(bool(r["asset_id"]) for r in models)}/9 份 GitHub 大件。每份 4096 次更新，每次 2048 窗。三组种子按 7651、7652、7653 排列。直接学生和蒸馏学生共享对应种子的初始化与抽样；蒸馏使用同种子教师，仅查询训练父。','',
          '下表先按父等权计算每组的单足绝对误差，再对已有种子取均值。各事件计数保留逐种子值。严格命中需要在真实确认前后 10 ms 内报告、该时刻已经真实确认且此前 40 ms 持续承重。未持续列包含所有可判且已报告的事件。','']
    def line(row):text.append('| '+' | '.join(str(x) for x in row)+' |')
    for split,label in [('validation','R1 的 6 个验证父，171 个可判阳性'),('stress','R2 的 11 个压力测试父，150 个可判阳性')]:
        text+=['## '+label,''];line(['模型','判据','全段 MAE / N','切换 MAE / N','±10 ms 命中','严格命中','报告时未持续','漏报'])
        text+=['|---|---|---:|---:|---:|---:|---:|---:|']
        for name in ('teacher','student','distill'):
            for rule in ('median','lower_q10'):
                z={r['seed']:r for r in scores if (r['split'],r['method'],r['rule'])==(split,name,rule)}
                if z:line([name,rule]+[f'{st.mean(r[k] for r in z.values()):.3f}' for k in ('force','transition')]+[' / '.join(str(z[s][k]) if s in z else '—' for s in SEEDS) for k in ('within10','within10_confirmed_and_sustained','detected_without_sustained','miss')])
        text+=['']
    text+=['## 同一起点的旧权重和新权重','',
           '共同从第 65 拍评分。各模型使用原历史长度，从各分支单独构建窗口。下表按方法汇总每个种子的 R2 和 P1 结果，种子间的计数取平均，不把它们相加当成独立事件。R2 计时与 P1 回顾筛选的困难样本分别评分。','']
    line(['方法','判据','R2 MAE / N','严格命中 / 150','P1 误认 / 96','P1 漏认 / 106','影子否决 / 549'])
    text+=['|---|---|---:|---:|---:|---:|---:|']
    for name,rule in sorted(set((r['method'],r['rule']) for r in reference)):
        z=[r for r in reference if r['method']==name and r['rule']==rule]
        line([name,rule]+[f'{st.mean(r[k] for r in z):.3f}' for k in ('r2_parent_median_mae_N','r2_within10_confirmed_and_sustained','p1_fp_of96','p1_fn_of106','p1_veto_of549')])
    text+=['','[训练身份及权重](identities.csv) · [逐种子评分](scores.csv) · [同窗对照](paired.csv) · [评分说明](../../../../scripts/p04/medium/评测说明.md) · [大件交付](../delivery.json)']
    (ROOT/'README.md').write_bytes(('\n'.join(text)+'\n').encode())
    print('models',len(models),'reference and challenge rows',len(reference))
if __name__=='__main__':main()
