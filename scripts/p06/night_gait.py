"""Read frozen log endpoints and every settled E12 score. Does not select checkpoints."""
import csv,json,subprocess
from night_native import cmd,dst
src=r'''
from pathlib import Path as P
import json,numpy as np,hashlib,csv
B=P('/root/autodl-tmp')
pool=B/'MCP-RL-w61-joint/work/w61/pool/jobs'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
jobs=[];panels=[];groups=[];timing=[];trains={};seen=set()
for kind in ('gait','fusion','rescore','finish','cross'):
 for p in sorted(pool.glob('P04-dev-S6-'+kind+'-*.json')):
    a=read(p)
    if a['state']!='ended' or a['exit_code']!=0:continue
    f=P(a['runtime'])/'work/p04'/p.stem;rec=read(f/'receipt.json')
    assert rec['ok'] and rec['id']==a['job']
    arm,seed=rec['arm'],rec['seed']
    if kind in ('gait','fusion'):
        start=read(f/'start.json')
        log=f/'progress.jsonl'
        assert sha(log)==rec['files']['progress.jsonl']
        t=[json.loads(r)for r in log.read_text().splitlines()]
        k=t[-1];last='update' if kind=='gait' else 'step'
        assert k[last]==(512 if kind=='gait' else 2048)
        row=dict(kind=kind,arm=arm,seed=seed,steps=k[last],log_records=len(t),at=k['at'],elapsed_s=k['elapsed_s'],
                 start_hash=start.get('initial',start.get('initial_sha256')),grid=start.get('schedule_sha256',start.get('sampler_sha')),sha=sha(log))
        if kind=='gait':
            assert rec['physics_steps']==838860800 and rec['policy_decisions']==8388608 and rec['optimizer_steps']==16384
            trains[arm,seed]=rec['checkpoint']['sha256']
            row.update(warning=k['totals']['warn_any'],fall=k['totals']['falls'])
            for name in ('mean_reward','speed_mae','contrast','bonus','abs_lateral','auxiliary_loss'):
                row[name]=float(np.mean([i[name]for i in t[-32:]]))
            row.update(last32_swap=sum(i['counts']['exchange_events'] for i in t[-32:]))
        else:
            row.update(loss=k['loss'],brier=k['brier'],peak_reserved_mib=max(i['reserved']for i in t))
        jobs.append(row)
    elif kind=='cross':
        assert sha(f/'events.csv')==rec['files']['events.csv']
        with (f/'events.csv').open(encoding='utf-8-sig')as stream:
            for h in csv.DictReader(stream):
                if h['parent']in ('XDR-05','XDR-49')and h['rule'] in ('pd9','persist6','adaptive'):
                    timing.append(dict(seed=seed,model=arm,**h))
    else:
        panel=rec['panel']
        assert rec['checkpoint']==trains[arm,seed] and (arm,seed,panel)not in seen
        seen.add((arm,seed,panel))
        for item in ('score/cases.npz','score/e11_signal_cases.npz','score/work500.npz','summary.json'):
            assert rec['files'][item]==sha(f/item)
        if kind=='rescore':
            proof=read(f/'recovery.json');orig=pool/(rec['original']+'.json')
            assert proof['original_sha']==sha(orig) and proof['original']==read(orig) and rec['physics_steps']==0
            assert all(rec['files']['original/'+k]==v for k,v in proof['files'].items())
        else:assert not (pool/(rec['original']+'.json')).exists() and rec['physics_steps']==23040000
        with np.load(f/'score/cases.npz')as z:c=dict(z)
        with np.load(f/'score/work500.npz')as z:w=dict(z)
        with np.load(f/'score/e11_signal_cases.npz')as z:e=dict(z)
        u=read(f/'summary.json');assert u['stops']==rec['stops'] and u['stops']['n']==320 and u['all384']['n']==384
        assert (w['windows'][1],w['gates'][1])==('restart1','body_10pct')
        assert np.array_equal(c['world'],e['world']) and np.array_equal(w['ids'],e['world'])
        assert np.array_equal(c['exchange_joint'],c['directed_dense_joint']&(c['post_switch_count']>0))
        meta=dict(arm=arm,seed=seed,panel=panel)
        for g in sorted(set(c['group'])):
            flag=c['group']==g
            groups.append(dict(**meta,group=str(g),n=int(flag.sum()),stop=int(c['dense_settled'][flag].sum()),switch=int((c['post_switch_count'][flag]>0).sum()),success=int(c['exchange_joint'][flag].sum())))
        valid=w['valid']&c['full']
        def mid(x):
            t=x[valid];t=t[np.isfinite(t)]
            return float(np.median(t)) if len(t)else None
        row=dict(**meta,kind=kind,task=p.stem,recorded=rec['original'],ok384=u['all384']['completed'],matrix=rec['matrix'],
          **{k:rec['stops'][k] for k in ('n','full','fall','joint_limit','nonfinite','before','settled','dense_settled','speed','progress','post_switch','directed_dense_joint','exchange_joint')},
          ever_stop=int(e['ever_stop'].sum()),valid=int(valid.sum()),post_slip10_mm=mid(w['slip_mm'][:,1,1]),post_work_J=mid(c['post_work_J']),post_J_m=mid(c['post_J_m']),
          post_m=mid(c['post_position_m']),stop_net_mm=mid(e['stop_net_m'])*1000 if valid.any() else None,
          force25_share=mid(c['post_force_share_25']),control25_share=mid(c['late__ctrl_frac25']),control25_rms_rad=mid(e['late__ctrl_rms25']),
          position25_share=mid(e['late__q_frac25']),joint_rate25_share=mid(e['late__dq_frac25']),
          reversed_fraction=mid(e['late__ctrl_reversing_fraction']),actor25_share=mid(e['late__normalized_actor_frac25']),
          switch_count=mid(c['post_switch_count']),alternate_force_share=mid(c['late_force_share_25']),
          duty_min=mid(e['late__load_fraction'].min(axis=1)),duty_max=mid(e['late__load_fraction'].max(axis=1)),
          receipt=sha(f/'receipt.json'),score=sha(f/'score/cases.npz'))
        assert row['exchange_joint']==int(c['exchange_joint'].sum())
        panels.append(row)
for kind in ('gait','fusion'):
 for seed in {t['seed'] for t in jobs if t['kind']==kind}:
    block=[t for t in jobs if t['kind']==kind and t['seed']==seed]
    assert len(block)==4 and len({(j['grid'],j['start_hash']) for j in block})==1 and block[0]['grid'] and block[0]['start_hash']
for name in ('now','lag30','straight'):
 assert len(set(v['matrix'] for v in panels if v['panel']==name))<=1
print(json.dumps([jobs,panels,groups,timing],allow_nan=False))
'''
if __name__=='__main__':
    blocks=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=src.encode()))
    for name,rows in zip(('training','gait','groups','anchor-force'),blocks):
        assert rows
        with (dst/(name+'.csv')).open('w',encoding='utf8',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for d in rows for k in d)),lineterminator='\n')
            w.writeheader();w.writerows(rows)
        print(name,len(rows))
