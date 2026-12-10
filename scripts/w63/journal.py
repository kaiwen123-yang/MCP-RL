"""Maintain W63's single live result index and dated sections in the existing S1 diary."""
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import os
import json
from pathlib import Path
import subprocess
import time
from w63.schedule import WORK, ROOT, TZ, FLAGS, now, read, save

REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63')
J=WORK/'journal-tree'
BASE='https://github.com/kaiwen123-yang/MCP-RL'

def git(cwd,*args):
    return subprocess.check_output(['git','-C',str(cwd),*args],text=True,stderr=subprocess.STDOUT).strip()

def counts():
    result={};tot=Counter();daily={};issues={};assets=[];reasons=Counter()
    for f in (WORK/'state').glob('*.json'):
        s=read(f)
        job=s['id'];folder=WORK/'jobs'/job
        if s['state']=='submitted':continue
        c=Counter()
        r=read(folder/'receipt.json') if (folder/'receipt.json').is_file() else {}
        typ=r.get('status',s['state'])
        if s['state']=='technical_interruption':
            message=None
            if (folder/'runner.log').exists():
                with (folder/'runner.log').open('rb') as body:
                    body.seek(max(0,body.seek(0,2)-6000));lines=body.read().decode(errors='replace').splitlines()
                message=lines[-1][:350] if lines else None
            c['technical_interrupted_tickets']=1
            issues[job]={'exit':s['exit_code'],'last_log_line':message}
        if job.startswith('a-columns-'):c['material_column_integration_steps']=r.get('closed_displacement_steps',0)+r.get('zero_stress_steps',0)
        if job=='a-spectrum-forecast':c['gpu_coupon_forecasts']=r.get('actual_gpu_forecasts',0)
        if job=='EF-option-clock-originals':c['historical_5kHz_rows_replayed']=r.get('archived_physics_rows_replayed',0)
        if job.startswith(('d-','d2-')):
            if 'physics_steps' in r:c['D_closed_new_robot_steps']=r['physics_steps']
            if typ=='exact_frozen_comparator_reuse':c['D_exact_old_comparators']=1
            if r.get('physics_steps',0)>0:c['D_original_new_episodes']=1
        if job.startswith('w63-b-'):
            c['B_closed_new_robot_steps']=r.get('physics_steps',0)
            c['B_physical_queries_closed']=r.get('real_queries',sum(q.get('query_steps',0)>0 for q in r.get('queries',[])))
        if job.startswith('c-three-actions-'):
            c['C_real_350ms_branches']=r.get('real_queries',0)
            c['C_robot_steps']=r.get('physics_steps',0)
            c['C_predictor_steps_separate']=r.get('predictor_steps',0)
            c['C_QP_projections']=r.get('new_qp_solves',0)
        if job.startswith(('E-train-','E3-train-')):c['E_formal_used']=r.get('used',0)
        if job.startswith(('F-pair-','F3-pair-')):
            c['F_formal_query']=r.get('real_queries',0)
            c['F_formal_pair']=int(c['F_formal_query']==2)
        if job.startswith('E3-train-'):
            c['E3_formal_robot_steps']=r.get('robot_physics_steps',0)
            c['E3_extra_execution_response_steps']=r.get('extra_response_physics_steps',0)
            c['E3_actual_policy_updates']=r.get('policy_updates',0)
        if job.startswith(('E3-greedy-','E3-curve-','E3-stochastic-','E3-qualify-')):
            category=job.split('-')[1]
            c['E3_'+category+'_closed_physical']=int(r.get('query_steps',r.get('robot_physics_steps',0))>0)
        if job.startswith(('F3-final-','F3-autonomous-')) and not job.endswith('statistics'):
            c['F3_'+job.split('-')[1]+'_unique_physical_queries']=r.get('real_queries',0)
        if job.startswith('rv3-value-'):
            c['reorientation_robot_steps']=r.get('physics_steps',0)
            c['reorientation_material_intervention_queries']=r.get('real_queries',0)
        if job.startswith(('reorient-C-directed-shuttle-','reorient-B-interior-source-')):
            c['reorientation_robot_steps']=r.get('physical_steps',r.get('physics_steps',0))
            c['reorientation_other_task_queries']=r.get('real_queries',int(r.get('query_steps',0)>0))
            c['reorientation_prediction_steps']=r.get('prediction_steps',0)
        if job.startswith('perf-reorient-') and r.get('measured_profile'):
            c['reorientation_E30_physical_steps']=r.get('physics_steps',0)
            c['reorientation_robot_steps']=r.get('physics_steps',0)
        if r.get('generation') and r.get('source_missing') is True:
            c['new_epoch_source_missing_receipts']=1
        if typ in ('blocked_own_prior_stage','unrun_preceding_identity'):c['unrun_predecessor']=1
        if r.get('reason'):reasons[str(r['reason'])[:100]]+=1
        c['settled_tickets']=1
        tot.update(c)
        day=s['closed'][:10];daily.setdefault(day,Counter()).update(c)
        case=dict(source_commit=s['source_commit'],state=s['state'],closed=s['closed'],outcome=typ,counts=c,
                  native_receipt=str(folder/'receipt.json') if r else None)
        for k in ('reason','stage_status','passed','new_qp_solves','real_queries','used_delta','used','formal_used','source_missing','actual_gpu_forecasts','rmse_N','initial_seed','query_steps','physical_s'):
            if k in r:case[k]=r[k]
        receipt=WORK/'published'/job/'complete.json'
        if receipt.exists():
            value=read(receipt);case['verified_assets']=value['assets'];assets.extend(value['assets'])
        result[job]=case
    # Each sealed fork result is definitive even while other forks share a live support parent.
    for parent in (WORK/'jobs').glob('w63-b-*'):
        for file in parent.glob('*/result.json'):
            r=read(file)
            if 'query_steps' not in r:continue
            c=Counter(B_sealed_physical_queries=int(r['query_steps']>0),B_sealed_query_steps=r['query_steps'],
                      B_sealed_missing_source=int(r['source_missing']),B_sealed_success=int(r['success']))
            day=datetime.fromtimestamp(file.stat().st_mtime,TZ).date().isoformat()
            tot.update(c);daily.setdefault(day,Counter()).update(c)
    return result,tot,daily,issues,reasons,assets

def clocks():
    files=list((WORK/'d-original').glob('*/raw/*/live.json'))+list((WORK/'jobs').glob('w63-b-*/*/live.json'))
    pool=read(WORK/'pool.json')
    active={v.removeprefix('w63-') for v in pool.get('shared_locked_slots',{}).values() if v.startswith(('w63-E3-','w63-F3-'))}
    for name in active:
        folder=WORK/'jobs'/name
        for pattern in ('support/live.json','*/live.json','A/*/query/live.json','B/*/query/live.json','A/*/support/live.json','B/*/support/live.json'):
            files.extend(folder.glob(pattern))
        if (folder/'source.json').exists():
            p=Path(read(folder/'source.json')['raw'])/'live.json'
            if p.exists():files.append(p)
    rows=[]
    for f in set(files):
        r=read(f)
        sim=r.get('physical_time_s',r.get('physical_s'))
        if sim is None:continue
        rows.append(dict(path=str(f.relative_to(WORK)),sim_clock_s=sim,pid=r.get('pid'),updated=f.stat().st_mtime))
    return sorted(rows,key=lambda r:r['updated'],reverse=True)

def archive_receipts():
    control=Path('/root/autodl-tmp/.mcp-rl-w63-h-20261203')
    if not control.is_dir():return None
    totals=Counter();today=Counter();now_day=now()[:10]
    for group in control.glob('*-cohorts.json'):
        names=read(group)
        totals['registered_cohorts']+=len(names)
        for name in names:
            directory=control/name
            signed=directory/'H-client-final.json'
            if not signed.is_file():continue
            receipt=read(signed)
            if not receipt.get('authorized') or receipt.get('phase')!='H_verified_D57_retired':continue
            k=Counter(signed_cohorts=1)
            for status,count,logical,freed in receipt['outcomes']:
                if status=='removed':
                    k.update(removed_paths=count,raw_bytes=logical,allocated_bytes_freed=freed)
            totals.update(k)
            if receipt['at'][:10]==now_day:today.update(k)
    old=Path('/root/autodl-tmp/.mcp-rl-w62-closed-20261130/batch-0239/H-client-final.json')
    return dict(scoped_cumulative=dict(totals),new_on_shanghai_date=dict(today),
                previous_independent_0239=read(old) if old.is_file() else None,
                archive_aggregate_complete=(control/'completion.json').is_file())

def reorientation_outcomes():
    groups={}
    for parent in sorted((WORK/'jobs').glob('rv3-value-*')):
        file=next((p for p in (parent/'receipt.json',parent/'running.json') if p.is_file()),None)
        rows=read(file)['branches'] if file else []
        groups[parent.name]=dict(closed_parent=bool(file and file.name=='receipt.json'),
            measured_queries=sum(r.get('query_steps',0)>0 for r in rows),
            complete_routes=sum(bool(r.get('success')) for r in rows),
            measured_query_substeps=sum(r.get('query_steps',0) for r in rows))
    result=dict(assigned_parents=8,maximum_queries=64,parents=groups,
        sealed_queries=sum(x['measured_queries'] for x in groups.values()),formal_learning_released=False,
        endpoint_job='rv3-paired-physical-endpoint-v1')
    file=WORK/'jobs'/result['endpoint_job']/'receipt.json'
    if file.is_file():
        record=read(file)
        result['endpoint_status']=record['status']
        result['paired']={k:{key:v[key] for key in ('matched_parents','material_relative','interval','decision')} for k,v in record['paired'].items()}
    return result

def reorientation_hold():
    path=WORK/'reorientation-20261203/hold-effective.json'
    if not path.is_file():return None
    r=read(path)
    return dict(request=r['hold_request_at'],verified_at=r['verified_at'],scheduler_pid=r['scheduler_pid'],
                sha256=r['hash_after'],superseded=r['superseded_by_lane'],protected_EF=r['protected_EF'],
                tail=r['tail_submitted'],first_superseded=r['first_superseded']['id'])

def snapshot():
    results,tot,days,issues,reasons,assets=counts()
    pool=read(WORK/'pool.json')
    streams=clocks()
    manifests=[row for p in sorted((WORK/'manifests').glob('*.json')) for row in read(p)['jobs']]
    manifests=list({r['id']:r for r in manifests}.values())
    touched={p.stem for p in (WORK/'state').glob('*.json')}
    contract=read(ROOT/'experiments/terrain_memory/s1-w63-research-contract.json')
    stamp=now();today=stamp[:10];state=pool.get('states',{})
    return dict(window='W63',status='in_progress',sampled=stamp,reorientation_hold=reorientation_hold(),reorientation_outcomes=reorientation_outcomes(),archive_receipts=archive_receipts(),base='de6eb624d74952ddf17e1228fd434293d2e4fa86',
        physical_scope='D57 simulation only',frozen_work='W62',contract=contract['plan'],background=FLAGS,
        formal_denominators={'E':contract['E'],'F':contract['F'],'memory':contract['memory_causality']},
        counts=dict(tot),shanghai_close_dates=days,technical_issues=issues,terminations=reasons,
        gpu_release_assets=len(assets),release_bytes=sum(a['size'] for a in assets),resource=pool,
        latest_native_clocks=streams[:25],distinct_runtime_commits=sorted({r['source_commit'] for r in manifests}),
        registered_unique=len(manifests),actual_commands={r['id']:dict(argv=r['argv'],source_commit=r['source_commit'],slots=r['slots']) for r in manifests if r['id'] in touched and (WORK/'jobs'/r['id']).is_dir()},
        registration_by_family=Counter(r.get('lane') or r['id'].split('-')[0] for r in manifests),
        held_sources=read(WORK/'held-sources.json') if (WORK/'held-sources.json').exists() else {},
        release_registration=read(WORK/'registration-state.json') if (WORK/'registration-state.json').exists() else 'development_open',
        source_stance_generation=read(WORK/'ef3/dispatch.json') if (WORK/'ef3/dispatch.json').exists() else None,
        jobs=results)

def describe(idx):
    at=idx['sampled'];day=at[:10];t=idx['counts'];d=idx['shanghai_close_dates'].get(day,{})
    title=f'#### {day} {at[11:16]} 上海 · W63 仿真'
    event=f'{day.replace("-","")}/w63/daily-auto-v1'
    n=lambda k:t.get(k,0)
    res=idx['resource']['resources'];cl=idx['latest_native_clocks']
    log=['',title,'',f'事件 ID `{event}`。D57 从 `de6eb624` 整合，逐任务冻结源码见[W63 运行索引](../{REL.as_posix()}/index.json)。检验源足受载后、释放前的决策能否改变异足执行及物理代价。','',
      f'按原件闭合归日，本上海日截至本次记录的新增量为 {json.dumps(d,ensure_ascii=False,sort_keys=True)}。累计 B 已闭合真实查询 {n("B_physical_queries_closed")}；D 新原路线回合 {n("D_original_new_episodes")}，独立复用 W62 原对照 {n("D_exact_old_comparators")}。E 优化器正式使用 {n("E_formal_used")}/204800；F 正式 {n("F_formal_pair")}/480 对，实际查询 {n("F_formal_query")}/960。进行中的物理时钟、开发回放和技术中断另列。','',
      f'材料柱原生积分累计 {n("material_column_integration_steps")} 步；GPU 同信息前瞻输出 {n("gpu_coupon_forecasts")} 个。对 24 条已有 5 kHz 轨迹的新半马尔可夫奖励核算共 {n("historical_5kHz_rows_replayed")} 行。这些量单列。','',
      '本项目由运行端直交 GitHub，停止 H 盘及个人电脑二次归档。保留活动、测试、续训、复现和待核输入。按实际剩余空间和在途承诺准入，旧回执只作历史记录，不能代替当前逐文件回读与依赖核查。','',
      f'现场共享池占用 {len(idx["resource"]["shared_locked_slots"])} 槽，W63 准入宽度 {idx["resource"]["width"]}，CPU {res["total_cpu_cores"]:.1f}/{res["quota_cores"]:.0f} 核，可用 RAM {res["available_ram_gib"]:.1f} GiB，GPU {res["gpu_util_percent"]}%、空闲显存 {res["free_gpu_mib"]} MiB，scratch {res["scratch_free_gib"]:.1f} GiB。已提交 {idx["resource"]["states"].get("submitted",0)} 张票据；其余依租约、原件或开发证据接续。','',
      f'技术中断/准入前撤回的票据累计 {len(idx["technical_issues"])}，按身份和最后物理时刻保留。D 第一版在约 2.05 s 原生检查点中断。固定格与动态足印前序的几何差异保留在原分母。同信息条件、硬界或执行通路不齐的任务保留未运行。','',
      f'原日志由 `work/w63/jobs/<id>/` 和 D 的 `work/w63/d-original/` 定位。逐项 size、SHA-256 和下载地址见索引，整组已核验资产 {idx["gpu_release_assets"]} 项、{idx["release_bytes"]} 字节。[D57 直传原件]({BASE}/releases/tag/w63-simulation-originals-001)。']
    log+=['',f'逐分支读取不可变 result.json，累计已封口 B 物理查询 {n("B_sealed_physical_queries")} 条、{n("B_sealed_query_steps")} 新子步，源缺失 {n("B_sealed_missing_source")} 条，任务成功 {n("B_sealed_success")} 条。共享同一前序的其他分支可仍在运行。']
    states=Counter(j['state'] for j in idx['jobs'].values())
    today=Counter(j['state'] for j in idx['jobs'].values() if str(j.get('closed',''))[:10]==day)
    log+=['',f'按任务状态独立计数，今日结算 {dict(sorted(today.items()))}，索引累计 {dict(sorted(states.items()))}。未运行票据不计物理失败，closed 也含诊断和媒体。今日具体解决项、未解项、代码与资源清理回执由当班人员在自动区外追加。']
    if n('D_original_new_episodes') and 'd2-queue-nominal-a-e30' in idx['jobs']:
        log+=['','队列预测控制器 A/nominal 的原路线 E30 已通过，30.000 s、150,000 子步。首版在保存原生派生对象时退出，修正版保持队列和偏置并移除不可序列化的派生缓存。其他扰动、B 案和更长资格以各自原回执为准。']
    if 'd2-original-matrix-numerics' in idx['jobs']:
        log+=['','D 的七个冻结矩阵中五份硬不可行证书按摘要保留。两份有原始可行点的矩阵分别经 59、14 次活动集迭代求解，求解段约 9.21、1.80 ms；完整在线控制耗时尚待测量。']
    if idx['counts'].get('B_sealed_physical_queries'):
        log+=['','按 5 kHz 原测力复算，16 个首版 P1 动态前序在旧 t_reg 的连续跨度为 32.2–39.8 ms，0/16 达到 40.0 ms。已跑样本保留旧标记，正式源注册改为原生连续加载 40 ms、下一可控时刻分支，并要求独立开发原件确认。']
    current=idx.get('source_stance_generation')
    hold=idx.get('reorientation_hold')
    if hold:
        log+=['',f'现场纠偏于 {hold["request"]} 执行，科学调度器 PID {hold["scheduler_pid"]}。未派 E3/F3 已分别结算 {hold["superseded"]["E3"]}/{hold["superseded"]["F3"]} 张；保留申请时已提交的 {len(hold["protected_EF"])} 张及缓存尾部 {len(hold["tail"])} 张。原预算为历史分母。后续只登记具备科学依据的开发工作。[现场回执](../{REL.as_posix()}/reorientation/hold-effective.json)。']
    elif current:
        log+=['',f'正式 E3/F3 沿原有 25/20 头预算，源足卸载和连续离地确认分别记录。新代源码 `{current["source_commit"][:12]}`，登记 SHA-256 `{current["registration_sha256"]}`。首版事件评分和未运行票据继续保留，额外响应物理单独计数。']
    if hold:
        log+=['',f'纠偏已结算整组记录的机器人原生步数 {n("reorientation_robot_steps"):,}，逐个 fresh/loaded 分支已封口 {idx["reorientation_outcomes"]["sealed_queries"]}/64 条（含仍在运行的父组），另有 {n("reorientation_prediction_steps"):,} 模型预测步。E30 记录以完整原路线为单位，累计 {n("reorientation_E30_physical_steps"):,} 物理步。此前的 12 材料、36 条力控柱均复用；新的物理结果、未运行分支、归约和程序见[纠偏原件记录](../{REL.as_posix()}/reorientation)。']
    archives=idx.get('archive_receipts')
    if archives:
        h=archives['scoped_cumulative'];d=archives['new_on_shanghai_date']
        log+=['',f'历史 H 归档按双端最终回执计数，不恢复传输。旧批次回执在本上海日记录释放 {d.get("removed_paths",0):,} 个路径、{d.get("allocated_bytes_freed",0):,} 分配字节，累计 {h.get("removed_paths",0):,} 个路径、{h.get("allocated_bytes_freed",0):,} 字节。双签 {h.get("signed_cohorts",0)}/{h.get("registered_cohorts",0)} 批。独立旧 0239 的最终回执单列，已取得为 {bool(archives["previous_independent_0239"])}。']
    if cl:log+=['',f'最近写入的原物理时钟 `{cl[0]["path"]}`，仿真 {cl[0]["sim_clock_s"]:.4f} s。']
    log+=['','视频 PTS 以各成片实测时间轴和原事件对齐，未成片条目标为待核。文献中采用了接触时机权限、同矩阵投影和耗散谱约束，GPU 批处理仅用于该批量工作负载。后继从冻结的同名任务回执恢复，已提交的 worker 继续使用其各自源码。','']
    return event,'\n'.join(log)

def upsert_daily_summary(body, date, block):
    """Update only this day's marked summary; preserve historical/manual entries."""
    begin=f'<!-- W63 daily auto begin {date} -->'
    end=f'<!-- W63 daily auto end {date} -->'
    rendered=begin+'\n'+block.strip()+'\n'+end
    left,right=body.count(begin),body.count(end)
    if left==right==0:
        anchor='<!-- W62 Shanghai events begin -->'
        return body.replace(anchor,rendered+'\n\n'+anchor,1) if anchor in body else body+'\n\n'+rendered+'\n'
    if left!=1 or right!=1 or body.index(begin)>=body.index(end):
        raise ValueError('Ambiguous W63 daily summary markers; existing journal preserved')
    start=body.index(begin);stop=body.index(end)+len(end)
    return body[:start]+rendered+body[stop:]

def commit_record():
    idx=snapshot(); event,block=describe(idx);date=idx['sampled'][:10]
    last=WORK/'journal-last.json';prev=read(last) if last.exists() else {}
    n=len(idx['jobs']);assets=idx['gpu_release_assets']
    mark=[date,n//24,assets//15,idx['release_registration'],bool(assets),bool(idx['counts'].get('D_original_new_episodes')),bool(idx['counts'].get('F_formal_pair')),bool(idx['counts'].get('E_formal_used'))]
    mark.extend([n//24,idx['counts'].get('B_sealed_physical_queries',0)//8,'sealed-fork-v1',
                 [v for v in ('d2-original-matrix-numerics','E-reward-development-A','F-scope-development-A','video-first-registered-source') if v in idx['jobs']]])
    mark.append((idx.get('source_stance_generation') or {}).get('registration_sha256'))
    mark.append('w63-daily-direct-v2')
    archive=idx.get('archive_receipts')
    if archive:mark.extend([archive['scoped_cumulative'].get('allocated_bytes_freed',0)//(32*1024**3),bool(archive['previous_independent_0239']),archive['archive_aggregate_complete']])
    mark.append((idx.get('reorientation_hold') or {}).get('sha256'))
    mark.extend([idx['counts'].get('reorientation_material_intervention_queries',0),
                 idx['counts'].get('reorientation_other_task_queries',0),idx['counts'].get('reorientation_E30_physical_steps',0),
                 'rv3-paired-physical-endpoint-v1' in idx['jobs']])
    mark.append(idx['reorientation_outcomes']['sealed_queries']//4)
    if prev.get('mark')==mark:return
    remote=git(J,'ls-remote','origin','refs/heads/main').split()[0]
    if subprocess.run(['git','-C',str(J),'cat-file','-e',remote+'^{commit}'],capture_output=True).returncode:
        git(J,'fetch','--no-tags','origin','refs/heads/main')
    git(J,'rebase',remote)
    doc=J/'docs/S1_DAILY_WORKLOG.md'
    body=upsert_daily_summary(doc.read_text(),date,block)
    doc.write_text(body)
    save(J/REL/'index.json',idx)
    reg=ROOT/'experiments/terrain_memory/w63/registration.json'
    if reg.exists():
        target=J/'experiments/terrain_memory/w63/registration.json';target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(reg.read_bytes())
        git(J,'add','--','experiments/terrain_memory/w63/registration.json')
    git(J,'add','--',str(REL/'index.json'),'docs/S1_DAILY_WORKLOG.md')
    if git(J,'diff','--cached','--name-only'):git(J,'commit','-qm','Record W63 Shanghai event '+event)
    git(J,'push','origin','HEAD:main')
    rev=git(J,'rev-parse','HEAD')
    save(last,dict(mark=mark,last_event=event,commit=rev,pushed=now()))
    print(now(),event,rev,flush=True)

def main():
    lock=(WORK/'journal.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (WORK/'ef3/dispatch.json').is_file():
        save(WORK/'ef3/journal-source.json',dict(pid=os.getpid(),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    while True:
        try:commit_record()
        except (OSError,subprocess.CalledProcessError,ValueError) as e:
            print(now(),type(e).__name__,getattr(e,'output',str(e))[-1200:],flush=True)
        time.sleep(30)
if __name__=='__main__':main()
