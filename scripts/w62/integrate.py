"""Serialize W62 lane commits, differential receipts and Shanghai worklog on non-forced main."""
from collections import Counter
from datetime import datetime,timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from learning.live_accounting import REVISION as E_ACCOUNTING, live as measured_e, science as measured_e_findings
from round_accounting import motion_epochs,joint_rounds,short_model_summary,component_evidence,active_telemetry
from settlement import summarize as settlement_summary
from daily import pool_days,incremental,selected_facts,video_examples,control_day_milestones,section as daily_section,install as install_summaries

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
BASE=Path('/root/autodl-tmp/MCP-RL-w62')
CONTROL=BASE.with_name(BASE.name+'-control')
MOTION=BASE.with_name(BASE.name+'-motion')/'work/w62/motion'
LEARNING=BASE.with_name(BASE.name+'-learning')
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
IDX=ROOT/REL/'index.json'
LOG=ROOT/'docs/S1_DAILY_WORKLOG.md'
WORK=BASE/'work/w62'
POOL=BASE.parent/'MCP-RL-w61-joint/work/w61/pool'
ARCH=BASE.parent/'.mcp-rl-w62-closed-20261130'
H61=BASE.parent/'.mcp-rl-w61-settled-20261130'
BRANCHES=('codex/w62','codex/w62-control','codex/w62-motion','codex/w62-learning')
BEGIN='<!-- W62 Shanghai events begin -->'
END='<!-- W62 Shanghai events end -->'


def read(p):
    return json.loads(p.read_text())


def atomic(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.writing');q.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n');q.replace(p)


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()


def authoritative_main():
    # The GitHub Git database is also used by this repository's verified D57 W61 publisher.
    from publish_s1_w59_git import api
    return api('/git/ref/heads/main','.object.sha')


def remote_parent():
    sha=authoritative_main()
    if subprocess.run(['git','-C',str(ROOT),'cat-file','-e',sha+'^{commit}'],
                      stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
        git('fetch','-q','--no-tags','origin','main')
        sha=authoritative_main()
        git('cat-file','-e',sha+'^{commit}')
    return sha


def mark(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:14]


def copy_outputs():
    for name in ('material','joint'):
        src=BASE/REL/name
        if not src.exists():continue
        for p in src.rglob('*.json'):
            dst=ROOT/REL/p.relative_to(BASE/REL)
            data=read(p)
            if not dst.is_file() or json.loads(dst.read_text())!=data:
                dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(p,dst)


def fields(previous):
    compact=ROOT/REL
    c=Counter(); x=dict(previous.get("controller_episodes",{})); E={}; proof={}
    for p in sorted((CONTROL/'work/w62').glob('runtime-*/work/w62-results/*/episodes/*.json')):
        if p.name.endswith('-resolved.json') or p.name=='index.json':continue
        d=read(p)
        if not d.get('attempt') or 'simulation_s' not in d:continue
        x[d['attempt']]=dict(stage=d.get('stage_status'),reason=d.get('reason'),s=d['simulation_s'],ended_unix=d.get('physical_ended_unix_s'),source=str(p))
    c['controller_episodes']=len(x);c['controller_substeps']=sum(round(d['s']/.0002) for d in x.values())
    motion,motion_support=motion_epochs(compact,MOTION,previous)
    c['motion_closed']=len(motion);c['motion_query_substeps']=sum(d['steps'] for d in motion.values())
    c['motion_support_substeps']=sum(motion_support.values())
    epaths=list((compact/'learning').glob('*/runs/*'))
    for er in epaths:
        p=er/'b0-e-development.json'
        if p.is_file():c['E_development_substeps']+=read(p)['physical_steps']
        p=er/'development-measured-secants.json'
        if p.is_file():c['E_development_secant_substeps']+=sum(v.get('total_new_steps',0) for v in read(p)['estimates'].values())
    for p in (compact/'learning').rglob('train-*.json'):
        d=read(p)
        if 'new_used' not in d:continue
        k=f"{d['method']}-{d['seed']}";E[k]=max(E.get(k,0),d['cumulative_used'])
        for f,n in [('new_used','E_real_used'),('closed','E_closed'),('requested','E_requested'),('observed','E_observed'),('excluded','E_excluded'),
                    ('new_physical_steps','E_training_substeps'),('new_response_physical_steps','E_secant_substeps')]:c[n]+=d.get(f,0)
        c['E_batches_updated']+=int(d['new_used']>0)
        a=d.get('algorithm',{})
        for k0 in ('accepted_actor_steps','actor_steps_accepted','actor_accepted','accepted_steps','actor_updates'):
            if isinstance(a.get(k0),(int,float)):c['E_actor_steps']+=int(a[k0]);break
        if isinstance(a.get('critic_updates'),(int,float)):c['E_critic_updates']+=a['critic_updates']
    c['E_8192']=sum(v==8192 for v in E.values())
    F,F_clocks,F_versions,F_counts=joint_rounds(WORK,previous,compact)
    c.update(F_counts)
    af=compact/'material/short-response.json'
    a=read(af) if af.is_file() else {}
    c['A_GPU_updates']=a.get('updates',0);c['A_fit_horizon_rows']=a.get('fit_rows',0)
    c['A_paired_validation_substeps']=a.get('evaluation_real_steps',0)
    registered=compact/"material/registered-revisit.json"
    if registered.exists():
        v=read(registered)["coverage"]
        c.update(A1_registered_windows=v["physical_windows"],A1_registered_distinct_materials=v["distinct_materials"],
                 A1_registered_model_replays=v["six_method_replays"],A1_registered_intervention_replays=v["within_method_intervention_replays"],
                 A1_registered_original_query_substeps_reused=v["original_0_2ms_query_steps"],
                 A1_registered_original_support_substeps_reused=v["original_0_2ms_support_steps"],
                 A1_registered_new_physics=v["new_physical_steps"],A1_registered_new_training=v["new_training_updates"])
    for p in compact.rglob('delivery/*.json'):
        d=read(p)
        if d.get('status')!='verified':continue
        for v in d.get('assets',[]):
            url=v.get('url',v.get('browser_download_url'))
            row=dict(size=v['size'],digest=v['digest'],url=url,asset_id=v.get('asset_id',v.get('id')))
            if v.get('release_id') is not None:row.update(release_id=v['release_id'],release_tag=v['release_tag'])
            proof[v['name']]=row
    c['github_assets']=len(proof);c['github_bytes']=sum(v['size'] for v in proof.values())
    return c,x,motion,motion_support,E,F,F_clocks,F_versions,a,proof


def step():
    from w62.storage.sealed_scratch import measure as sample_native_disk_blocks
    disk_blocks=sample_native_disk_blocks()
    upstream=remote_parent()
    for ref in (upstream,*BRANCHES):
        git('merge','-q','--no-edit',ref)
    copy_outputs()
    old=read(IDX) if IDX.exists() else {}
    c,x,motion,motion_support,e,f,f_clocks,f_versions,a,proof=fields(old)
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    day=now.date().isoformat()
    arch=read(ARCH/'state.json') if (ARCH/'state.json').exists() else {}
    old_h=read(H61/'D57-final.json') if (H61/'D57-final.json').exists() else {}
    totals=[r for b in arch.get('completed',[]) for r in b.get('counts',[]) if r[0]=='removed']
    c['H_new_batch_retired_files']=sum(r[1] for r in totals)
    c['H_new_batch_freed_bytes']=sum(r[3] for r in totals)
    c['H_W61_prior_retired_files']=sum(r[1] for r in old_h.get('counts',[]) if r[0]=='removed')
    c['H_W61_prior_freed_bytes']=sum(r[3] for r in old_h.get('counts',[]) if r[0]=='removed')
    pool=read(WORK/'pool/state.json')
    # Update on scientific/delivery events; stable clocks remain in the live sampler.
    branches={b:git('rev-parse',b) for b in BRANCHES}
    recorded_updates={k:v for k,v in c.items() if k.startswith('E_')}
    live_e,days_e,e_clocks=measured_e(ROOT/REL,LEARNING)
    e_findings=measured_e_findings(ROOT/REL)
    joint_evidence=component_evidence(ROOT/REL,f_clocks)
    from d_accounting import facts as d_disturbance_evidence
    joint_evidence.update(d_disturbance_evidence(ROOT/REL))
    transport_file=ROOT/REL/'operations/github-transport.json'
    transport=read(transport_file) if transport_file.is_file() else {}
    eligibility={str(p.relative_to(WORK)):read(p) for p in WORK.glob('w62-f16-world-response-*/eligibility.json')}
    settlement=settlement_summary(ROOT/REL,BASE,CONTROL,MOTION,x,f_versions,eligibility,pool,arch,old_h)
    # New scientific events and sealed batches still drive publication. Individual live ticks are sampled separately.
    e_events={k:live_e[k] for k in ('E_collector_batches_released','E_original_evaluations_closed','E_curve_episodes_closed',
        'E_legacy_windows_closed','E_reachable_queries_closed')}
    marker_day="after_science_settlement" if settlement["science_status"].startswith("settled") else day
    stable_c={k:v for k,v in c.items() if not k.startswith("F_") or not k.endswith("observed_lower_bound")}
    marker=mark(["W62-day-first-v1","release-volume-receipt-v2",marker_day,branches,stable_c,motion,f,a.get('heldout_status'),arch.get('current'),pool['width'],
                 E_ACCOUNTING,e_events,eligibility,settlement['science_status'],settlement['can_finish_project_publisher'],transport.get('verified_GitHub_main'),{k:v['sha256'] for k,v in e_findings.items()},{k:v['sha256'] for k,v in joint_evidence.items()}])
    for k,v in live_e.items():c[k]=v
    if marker==old.get('event_signature'):
        if git('rev-parse','HEAD')!=upstream:push()
        return
    prior=old.get('actual',{});delta={k:v-prior.get(k,0) for k,v in c.items() if v!=prior.get(k,0)}
    e_reconciled=bool(e_clocks and old and old.get('E_accounting_revision')!=E_ACCOUNTING)
    if e_reconciled:
        # Reclassification of historical receipts is not another experimental increment.
        delta={k:v for k,v in delta.items() if k not in live_e}
    daily=dict(old.get('daily_entered',{}));counts=Counter(daily.get(day,{}));counts.update(delta);daily[day]=dict(counts)
    for key,values in days_e.items():
        # Use observed end-of-Shanghai-day stocks for acquisition, and separately for credited updates.
        daily[key]={**daily.get(key,{}),**dict(values)}
    f_boundaries=sorted((ROOT/REL/"joint/day-boundaries").glob("at-????????T000000.json"))
    if f_boundaries:
        previous_f=Counter()
        for path in f_boundaries:
            boundary=read(path);end_f=Counter(boundary["counts"]);diff=Counter(end_f);diff.subtract(previous_f)
            day_before=(datetime.fromisoformat(boundary["boundary"]).date()-timedelta(days=1)).isoformat()
            daily[day_before]={**daily.get(day_before,{}),**dict(diff)}
            previous_f=end_f
        current_f=Counter({k:v for k,v in c.items() if k.startswith("F_")})
        current_f.subtract(previous_f)
        daily[day]={**daily.get(day,{}),**dict(current_f)}
    release='https://github.com/kaiwen123-yang/MCP-RL/releases/tag/w62-research'
    volume_file=ROOT/REL/'release-volumes.json'
    volume_directory=read(volume_file) if volume_file.is_file() else {}
    routing_path=ROOT/REL/'control/release-routing-live.json'
    routing=read(routing_path) if routing_path.is_file() else None
    failed=[k for k,d in x.items() if d['stage']!='passed'];passed=[k for k,d in x.items() if d['stage']=='passed']
    pool_path=WORK/'pool/samples.jsonl'
    pool_day=pool_days(pool_path,old.get('pool_day_accounting',{}))
    peak=max((item['peak_slots'] for item in pool_day.get('days',{}).values()),default=0)
    allfacts={**e_findings,**joint_evidence}
    known={**old.get('E_scientific_evidence',{}),**old.get('component_scientific_evidence',{})} if 'daily_curated_findings' in old else {}
    changed={key for key,r in allfacts.items() if known.get(key,{}).get('sha256')!=r['sha256']}
    curated=selected_facts(day,old.get('daily_curated_findings',{}),allfacts,changed)
    videos={**old.get('daily_video_examples',{}),**video_examples(ROOT/REL)}
    control_marks=control_day_milestones(x)
    archived_state=arch.get('state')
    live_files=list(POOL.glob('jobs/w62*.json'));jobs=[read(p) for p in live_files]
    live,admission=active_telemetry(jobs,WORK,pool,POOL)
    cap={'source':str(WORK/'pool/state.json'),'observed_peak_W62_period':peak,'measured_admission_after_claims':admission,'sealed_native_disk_blocks':disk_blocks,**pool}
    snap=dict(status=settlement['science_status'],settlement=settlement,execution_domain=dict(platform='D57 Go2/MuJoCo simulation',hardware_episodes=0,NX_timing_measured=False),shanghai=now.isoformat(),event_signature=marker,source_branches=branches,actual=dict(c),
        daily_entered=daily,daily_curated_findings=curated,pool_day_accounting=pool_day,daily_video_examples=videos,controller_episodes=x,motion_episodes=motion,E_used_by_head=e,F_closed_rounds=f,F_eligibility=eligibility,
        D_disturbance_scientific_outcome='control/d-scientific-outcome.json',E_accounting_revision=E_ACCOUNTING,GitHub_transport_recovery=transport,
        E_acquisition=dict(runtimes=e_clocks,settled_update_receipt_totals=recorded_updates,
            definition="Requested and closed use the actual request and event ledgers. Used requires a sealed optimizer update. Active physics uses the most recent flushed substep clock. Native qualification, curve, reachable protocol and additional secant steps are separate."),
        E_scientific_evidence={k:{n:r[n] for n in ('sha256','path')} for k,r in e_findings.items()},
        component_scientific_evidence={k:{n:r[n] for n in ('sha256','path')} for k,r in joint_evidence.items()},
        motion_support_by_case=motion_support,F_actual_physical_runs=f_clocks,F_runtime_versions=f_versions,
        F_source="Each physical F support/query is attributed to its runtime and phase. Closed query counts require candidate/outcome records. Observed lower bounds include open 5 kHz clocks with the common prefix removed from every clone.",
        F_day_boundaries=[str(p.relative_to(ROOT/REL)) for p in f_boundaries],
        A2_independent_evidence=(dict(status=a['heldout_status'],model_sha256=a.get('sha256'),evaluation_substeps=a.get('evaluation_real_steps')) if a else {}),
        formal_budget=dict(E_heads=15,E_events=122880,learned_curve_cases=90,separate_untrained_curve_references=4,old_long_windows=120,separate_untrained_legacy_controls=16,
            separate_learned_reachable_protocol=90,separate_untrained_reachable_controls=12,
            F_training_pairs=144,F_train_queries=288,F_unseen=96,F_factorial=96),
        published_GitHub_assets=proof,release=release,release_catalog=(REL/'release-volumes.json').as_posix(),
        release_volumes=volume_directory.get('volumes',[]),release_routing_observation=routing,pool=cap,active_physical_leases=live,
        archive=dict(supplement=arch,prior_W61_batch_manifest=read(H61/'manifest-meta.json'),prior_W61_D57_final=old_h),
        source_root=str(BASE),single_log='docs/S1_DAILY_WORKLOG.md',background=dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
    atomic(IDX,snap)
    if not old:
        cur=IDX.parent.parent/'current.json'
        d=read(cur);d.update(status='W62 executing',current_task='W62 shared execution and six research lanes',
            latest_execution_state=str(IDX.relative_to(ROOT)),observed_server_live=True,new_window_started=True,
            continuation='Use the W62 index actual counters, immutable job runtimes and lease owners. The W62 publication-time zero counters are frozen history.')
        for k in ('new_window_training_used','new_window_physics_substeps'):d.pop(k,None)
        d['actual_counts_source']=str(IDX.relative_to(ROOT));atomic(cur,d)
    t=LOG.read_text(); first_day=not any(ev.get('date')==day for ev in old.get('recent_events',[]))
    lines=['',f'### {day} {now:%H:%M} 上海 · w62/{marker}','']
    previous_routing=old.get('release_routing_observation') or {}
    if routing and routing['accepted_new_original']['asset_id']!=(previous_routing.get('accepted_new_original') or {}).get('asset_id'):
        accepted=routing['accepted_new_original']
        lines.extend([f"GitHub 主卷在 {routing['observed_at']} 经实际 API 枚举为 {routing['primary_asset_count']:,} 项。每卷最多接收 1,000 项。"
                      f"D57 共用发布目录和同名资产锁，按实际可用空间准入。F 的新原件 {accepted['size']:,} 字节已通过新入口上传，"
                      f"GitHub 资产 ID 为 {accepted['asset_id']}。已发布 B/C 视频重试时复用原资产 ID {routing['existing_motion_asset_id']}。"
                      f"发布进程、逐项摘要和旧回执核验见[发布记录](../{(REL/'control/release-routing-live.json').as_posix()})。此次行政调整新增机器人仿真子步和策略更新均为 0。",''])
    if routing and routing.get('A1_accepted'):
        specimen=routing['A1_accepted']['asset'];raw=routing['routed_D_original']['asset'];archive=routing['H']
        phrase=f"真实材料数据包，资产 ID {specimen['asset_id']}"
        if phrase not in t:
            update=(f"{routing['observed_at']} 主卷有 {routing['primary_asset_count']:,} 项，其中 {routing['remote_uploaded']:,} 项已上传、"
                    f"{routing['remote_starters']} 项在传。A1 自有发布入口已通过同一容量路由交付 {specimen['size']:,} 字节的{phrase}。"
                    f"D 扰动原件 {raw['size']:,} 字节，资产 ID {raw['asset_id']}。H 的 {archive['exercised_batch']} 按实际 Release 和资产 ID 复核来源，"
                    f"完成 {archive['H_verified_paths']:,} 个路径、{archive['H_logical_bytes']:,} 逻辑字节的逐文件读回。")
            # A previous live writer could merge the new receipt before loading this
            # event formatter. Preserve its timestamp and replace just the repeated routing paragraph.
            prior_line=next((line for line in t.splitlines() if line.startswith("GitHub 主卷在 "+routing['observed_at']+" 经实际 API 枚举为 ")
                             and f"资产 ID 为 {routing['accepted_new_original']['asset_id']}" in line),None)
            if prior_line and t.count("D57 共用发布目录和同名资产锁")>1:t=t.replace(prior_line,update,1)
            else:lines.extend([update,''])
    prior_ids={v['id'] for v in old.get('release_volumes',[])}
    for volume in volume_directory.get('volumes',[]):
        if volume['number']>1 and volume['id'] not in prior_ids:
            lines.extend([f"GitHub 在已有卷容量用完后为真实待传原件建立第 {volume['number']} 卷，Release ID {volume['id']}。"
                          f"各资产在原回执中记录实际所属卷、大小和 SHA-256。[本卷原件]({volume['url']}) · [分卷目录](../{(REL/'release-volumes.json').as_posix()})",''])

    if first_day:
        lines+=['本日 W62 在新控制器上检验同一世界地块的跨足复用。资格按控制器、A/B 案例逐级取得。共同力域保持固定，材料估计、步态、规划、任务动力学、事件策略与联合训练分别保留对照。W61 运行和旧归档沿原身份接续。','']
    lines += [text for sentence in incremental(delta,c) for text in (sentence,"")]
    if e_reconciled:
        lines+=['E 的旧累计从已结算优化批次读取。现已将实际采集请求、闭合事件、物理步数与优化器真正使用的样本分别归账。各历史日的修订采用上海日界实测快照，本次新增字段保留实际新工作的口径。','']
        for closed_day,v in sorted(days_e.items()):
            if closed_day<day:
                lines += [f"上海 {closed_day} 归集修订后，当日实际请求 {v['E_requested']}、闭合 {v['E_closed']}、入训 {v['E_real_used']}，采集物理下限 {v['E_training_substeps']} 步、接受 actor 更新 {v['E_actor_steps']} 次、critic 更新 {v['E_critic_updates']} 次。",'']
    prior_e=old.get('E_scientific_evidence',{})
    for key,r in e_findings.items():
        if prior_e.get(key,{}).get('sha256')!=r['sha256']:
            lines += [r['text']+f" [实际记录](../{REL.as_posix()}/{r['path']})",'']
    for key,r in joint_evidence.items():
        if old.get('component_scientific_evidence',{}).get(key,{}).get('sha256')!=r['sha256']:
            lines += [r['text']+f" [配对执行记录](../{REL.as_posix()}/{r['path']})",'']
    previous_route=old.get('GitHub_transport_recovery') or {}
    if transport and transport.get('verified_GitHub_main')!=previous_route.get('verified_GitHub_main'):
        lines += [f"GitHub 学术代理在本次故障期间返回 {transport['observed_HTTP_503']} 次 HTTP 503。已在 W62 单一发布工作树使用 D57 直连，正常非强推恢复，发布端回执与独立 GitHub 查询均确认 main 提交 {transport['verified_GitHub_main'][:12]}。实验物理及训练重启数为 {transport['training_or_physics_restarts']}。[网络回执](../{REL.as_posix()}/operations/github-transport.json)",'']
    api_proof=transport.get("verified_Git_database_replay")
    if api_proof and api_proof!=previous_route.get("verified_Git_database_replay"):
        lines += [f"原生 Git HTTPS 再次遭遇 TLS 中断时，已有 GitHub Git 数据库发布路径完成非强制快进。D57 对对象摘要、远端父链与最终 main 提交 {api_proof['commit'][:12]} 完成核验。运行中的物理与训练继续使用各自冻结版本。[回执](../{REL.as_posix()}/operations/github-transport.json)",'']
    newx=[k for k in x if k not in old.get('controller_episodes',{})]
    if newx:lines+=['控制任务本次结束 '+ '、'.join(f"{k}（{x[k]['stage']}，{x[k]['s']:.3f}s）" for k in newx)+'。','']
    newm=[k for k in motion if k not in old.get('motion_episodes',{})]
    for k in newm:
        d=motion[k];lines+=[f"{k} 完成 {d['steps']} 个 query 子步，终止 {d['result']}，指定 source {d['sources']}、释放后异足配对 {d['pairs']}、达标 {d['matches']}。向外 {d['progress']:.4f} m，回家误差 {d['home_error']:.4f} m。首个达标事件 {d['first_match']}。",'']
    if not old:
        lines+=['复核 OSQP 1.0.5 原限 4000 次的八组真实矩阵。原求解八组到限，消元五组 solved、两组 solved inaccurate、一组仍到限。近零端点重放确认参考约 5.94e-30 N，重放端点同号；实测力保持独立反解。C0 首版在 2.052 s 有两次快照序列化中断，修复后换身份。','',
                'A 采用世界格恢复状态和正的法向谱，仅从可测足底位移/载荷估计。三种机器人材料上，spectrum NNLS 的独立查询 RMSE 为 2.655、3.194、0.475 N，新方法为 20.427、5.019、9.997 N。冻结 PANN、KV、embedding、条件低秩均保存在同一比较中。训练端实测新短模型用 1,896 个时间点与时域组合做 600 个 GPU 更新，尚无长时域梯度资格。','',
                'B0 完整六条开发合计 96,000 物理子步，E 的定向执行几何另做 70,680 步。开发视频以 25 fps 保存全窗；控制 E30 以 30 fps 保存 901 帧，首末 PTS 0 与 30 s，关键帧、测力、机身位置可按 control/attempts 回溯。上轮文献落实于本轮等式消元、可达力约束、拓扑内搜索与有限步适配。','',
                'D57 原进程核查确认 W61 无在跑物理锁；PID 685397 为终评调度、466864 为媒体、695585 为整合，H 归档独立，另有 dog-and-arm 在用 GPU。W61 于23:15发布的7/8槽是共享池瞬时量，其中含 W62，不增加 W61 训练或证明 W61 复训。','']
    if a.get('heldout_status')=='completed' and old.get('A2_independent_evidence',{}).get('status')!='completed':
        lines += [short_model_summary(a)+' [实际记录](../'+REL.as_posix()+'/material/short-response.json)','']
    newversions=sorted(set(f_versions)-set(old.get('F_runtime_versions',{})))
    if newversions:
        lines += ['F 已登记的独立运行身份为 '+ '、'.join(f"{n}（源码 {f_versions[n]['sha'][:12]}）" for n in newversions)+'。每个身份的开发、训练、未见实例评价与四格查询分别留存。','']
    for key,r in sorted(eligibility.items()):
        if old.get('F_eligibility',{}).get(key)!=r:
            if "prior_nominal_B0_evidence" in r:
                regimes="、".join(f"{case} 案 {len(window)} 条" for case,window in r["prior_nominal_B0_evidence"].items())
                body=f"已保存的原 B0 开发窗口含 {regimes}。"
            elif isinstance(r.get("opportunity_sources"),list):
                body=f"已符合此身份判定的证据窗口共 {len(r['opportunity_sources'])} 条。"
            else:
                body=""
            lines += [f"F 运行 {key.split('/')[0]} 的放行状态为 {r.get('state','pending')}。{body}原资格和未运行分母保留。",'']
    for path,round_result in sorted(f.items()):
        if path in old.get('F_closed_rounds',{}):continue
        lines += [f"F 的 {path.split('/')[0]}、{round_result['phase']}、{round_result['arm']} 种子 {round_result['seed']} 第 {round_result['idx']} 项闭合。真实 query {round_result['queries']} 个、{round_result.get('real_query_substeps',0)} 个子步，完成整窗 {round_result.get('completed_windows',0)} 个，机制命中 {round_result.get('query_matches',0)} 个，A/C 块更新分别 {round_result['updates_A']}/{round_result['updates_C']} 次。",'']
        if round_result["phase"]=="train" and round_result["queries"]==2:
            b=round_result.get("measured_branches",{});plus=b.get("plus",{});minus=b.get("minus",{})
            if all(q.get("physical_cost") is not None and q.get("joint_cost") is not None for q in (plus,minus)):
                text=(f"训练材料 {round_result.get('specimen')}、{plus.get('case')} 案 {plus.get('gap_regime')}。正/负候选物理成本 {plus['physical_cost']:.5f}/{minus['physical_cost']:.5f}，"
                     f"含校准项的目标 {plus['joint_cost']:.6f}/{minus['joint_cost']:.6f}。")
                if plus.get("active_C_decisions") is not None and minus.get("active_C_decisions") is not None:
                    text+=f"已激活 C 决策 {plus['active_C_decisions']}/{minus['active_C_decisions']} 次。"
                attribution=round_result.get("pair_cost_attribution",{})
                if attribution:
                    text+=f"优化器实际采用 {attribution['optimizer_objective']}，正减负差 {attribution['plus_minus_optimizer_loss']:.7g}。"
                elif round_result.get("optimizer_losses") and len(round_result["optimizer_losses"])==2:
                    objective=round_result["optimizer_losses"];text+=f"优化器输入的正减负差 {objective[0]-objective[1]:.7g}。"
                if plus['physical_cost']==minus['physical_cost'] and plus['joint_cost']!=minus['joint_cost']:
                    text+="本对的物理成本相同，联合成本之差来自材料校准项。"
                lines+=[text,""]
    if delta.get('github_assets') or not old:
        lines += [f"GitHub Release 已核累计 {len(proof)} 项、{c['github_bytes']} 字节，逐件 URL、size、SHA-256 随 W62 索引。代码合入父链 {git('rev-parse','--short','HEAD')}，发布进程会核对远端 main。",'']
    if delta.get('H_new_batch_freed_bytes') or delta.get('H_W61_prior_freed_bytes') or not old:
        lines += [f"H 盘补档已回读并实际释放 {c['H_new_batch_retired_files']} 项、{c['H_new_batch_freed_bytes']} 字节；原 W61 批次单列，D57 已确认释放 {c['H_W61_prior_freed_bytes']} 字节。当前补档阶段 {archived_state}。",'']
    r=pool['resources']
    oldpool=old.get('pool',{})
    if not old or first_day or oldpool.get('width')!=pool['width']:
        lines += [f"D57 此刻占用 {len(pool['slots'])}/{pool['width']} 个物理槽，cgroup 实测 {r['total_cpu_cores']:.2f}/{r['quota_cores']:.0f} 核，"
                  f"可回收后 RAM 余 {r['available_ram_gib']:.2f} GiB，GPU 空余 {r['free_gpu_mib']} MiB，IO pressure {r['io_pressure_pct']}%，scratch 余 {r['scratch_free_gib']:.1f} GiB。",'']
    if settlement["science_status"].startswith("settled") and old.get("status")!=settlement["science_status"]:
        lines += [f"W62 的已登记科学队列按自然状态收尾。E 实际入训 {c['E_real_used']}/122880，真正训练到 8192 的头有 {c['E_8192']} 个，旧十二目标学习头长窗实际结束 {c['E_legacy_windows_closed']}/120。"
                  f"F 实际训练 {c['F_train_pairs']}/144 对、{c['F_train_queries']}/288 个真实查询，未见评价 {c['F_final_queries']}/96、另行四格 {c['F_factorial_queries']}/96。"
                  "各身份的失败与条件未运行项见最终 E 结果、F 头终态及运行索引。所述物理为 D57 的 Go2 仿真；实机回合为零，NX 时延未测。",'']
        cur=IDX.parent.parent/'current.json'
        current=read(cur)
        if current.get('actual_counts_source')==str(IDX.relative_to(ROOT)):
            current.update(status='W62 '+settlement['science_status'],current_task='W62 released research outcomes',latest_execution_state=str(IDX.relative_to(ROOT)))
            atomic(cur,current)
    if not any(t.strip() for t in lines[2:]):
        changed_branches=[(b,sha) for b,sha in branches.items() if old.get("source_branches",{}).get(b)!=sha]
        if changed_branches:
            lines += ["本次整合的源码与运行回执为 "+"、".join(f"[{git('show','-s','--format=%h %s',sha)}](https://github.com/kaiwen123-yang/MCP-RL/commit/{sha})" for b,sha in changed_branches)+"。",""]
        else:
            lines += ["已按新的记录口径刷新实际科学分母与已验证回执。[时钟和来源](../"+REL.as_posix()+"/index.json)",""]
    snap['recent_events']=(old.get('recent_events',[])+[dict(date=day,marker=marker)])[-30:];atomic(IDX,snap)
    block='\n'.join(lines)
    if BEGIN not in t:
        title,sep,rest=t.partition('\n');t=title+sep+'\n'+BEGIN+'\n## W62 实际执行\n'+block+'\n'+END+'\n'+rest
    else:t=t.replace(END,block+'\n'+END,1)
    t=install_summaries(t,daily_section(daily,curated,pool_day.get('days',{}),videos,day,now,"../"+REL.as_posix(),control_marks))
    LOG.write_text(t)
    git('add','--',str(REL),str(REL.parent/'current.json'),'docs/S1_DAILY_WORKLOG.md')
    git('commit','-qm','Record W62 measured work and Shanghai receipts '+marker)
    push()


def recent_verified_routes():
    log=WORK/'github-integrator.log'
    if not log.is_file():return []
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-262144))
        lines=f.read().decode(errors='replace').splitlines()
    receipts=[]
    for line in lines:
        fields=line.split(' ',2)
        if len(fields)==3 and fields[0]=='verified' and len(fields[1])==40 and fields[2].startswith(('native Git push','verified GitHub Git database')):
            receipts.append((fields[1],fields[2]))
    return receipts[-3:]


def git_database_push(rev):
    parent=remote_parent()
    if parent==rev or subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor',rev,parent],
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
        return parent
    git('merge-base','--is-ancestor',parent,rev)
    from w61.publish import publish as publish_git_database
    publish_git_database(rev)
    return authoritative_main()


def push():
    rev=git('rev-parse','HEAD')
    prior=recent_verified_routes()
    prefer_api=len(prior)==3 and all(r.startswith('verified GitHub Git database') for _,r in prior)
    api_route='verified GitHub Git database replay and fast-forward'
    remote=None;route=None
    if prefer_api:
        try:
            remote=git_database_push(rev);route=api_route
        except subprocess.CalledProcessError:
            # One verified fast-forward can already have completed before a lost acknowledgement.
            # A subsequent native push uses the same commit and never forces a divergent ref.
            print('Attempting native Git after a GitHub database transport interruption',flush=True)
        except ValueError as error:
            if not str(error).startswith('Additional Git header '):raise
    if remote is None:
        command=['git','-C',str(ROOT),'-c','credential.helper=!gh auth git-credential','push','origin','HEAD:refs/heads/main']
        result=subprocess.run(command,text=True,capture_output=True)
        if result.stderr:print(result.stderr.strip(),flush=True)
        remote=authoritative_main()
        route='native Git push / authenticated GitHub ref verification'
        if result.returncode and remote!=rev:
            incorporated=subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor',rev,remote],
                                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
            if not incorporated:
                transient=('error: 503','error: 502','error: 504','gnutls','connection reset','empty reply','timed out','connection timeout','unexpected eof')
                if not any(term in result.stderr.lower() for term in transient):
                    raise subprocess.CalledProcessError(result.returncode,command)
                remote=git_database_push(rev);route=api_route
    if remote!=rev:
        parent=remote_parent()
        git('merge-base','--is-ancestor',rev,parent)
        remote=parent
    atomic(WORK/'main-receipt.json',dict(commit=rev,observed_remote=remote,route=route,
        verified_prior_acknowledgements=prior,preferred_database_after_three_verified_fallbacks=prefer_api,
        shanghai=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
    print('verified',rev,route,flush=True)


if __name__=='__main__':
    sources=[Path(__file__),Path(__file__).with_name('round_accounting.py'),Path(__file__).with_name('d_accounting.py'),Path(__file__).with_name('settlement.py'),Path(__file__).with_name('daily.py'),
             Path(__file__).parent/'learning/live_accounting.py',Path(__file__).parent/'learning/counts.py',Path(__file__).parent/'storage/sealed_scratch.py']
    def implementation():
        tracked=(*sources,Path(__file__).with_name('dedicated_evidence.py'),ROOT/'scripts/w61/publish.py', ROOT/'scripts/publish_s1_w59_git.py')
        return [hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked]
    launched=implementation()
    with (WORK/'github-integrator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:step()
            except subprocess.CalledProcessError as e:
                if git('ls-files','-u'):raise
                print('Git transport or concurrent publication',e,flush=True)
            if IDX.is_file() and read(IDX).get('settlement',{}).get('can_finish_project_publisher'):
                receipt_file=WORK/'main-receipt.json'
                if receipt_file.is_file() and read(receipt_file).get('commit')==git('rev-parse','HEAD'):
                    print('W62 scientific queues, publications and current H closure accounted',flush=True)
                    break
            if implementation()!=launched:
                # A merged accounting change takes effect between complete steps under the same single-writer service.
                os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve())])
            time.sleep(92)
