"""Maintain W63's single live result index and dated sections in the existing S1 diary."""
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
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
        if job.startswith('E-train-'):c['E_formal_used']=r.get('used',0)
        if job.startswith('F-pair-'):
            c['F_formal_query']=r.get('real_queries',0)
            c['F_formal_pair']=int(c['F_formal_query']==2)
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
    return result,tot,daily,issues,reasons,assets

def clocks():
    files=list((WORK/'d-original').glob('*/raw/*/live.json'))+list((WORK/'jobs').glob('w63-b-*/*/live.json'))
    rows=[]
    for f in files:
        r=read(f)
        sim=r.get('physical_time_s',r.get('physical_s'))
        if sim is None:continue
        rows.append(dict(path=str(f.relative_to(WORK)),sim_clock_s=sim,pid=r.get('pid'),updated=f.stat().st_mtime))
    return sorted(rows,key=lambda r:r['updated'],reverse=True)

def snapshot():
    results,tot,days,issues,reasons,assets=counts()
    pool=read(WORK/'pool.json')
    streams=clocks()
    manifests=[row for p in sorted((WORK/'manifests').glob('*.json')) for row in read(p)['jobs']]
    contract=read(ROOT/'experiments/terrain_memory/s1-w63-research-contract.json')
    stamp=now();today=stamp[:10];state=pool.get('states',{})
    return dict(window='W63',status='in_progress',sampled=stamp,base='de6eb624d74952ddf17e1228fd434293d2e4fa86',
        physical_scope='D57 simulation only',frozen_work='W62',contract=contract['plan'],background=FLAGS,
        formal_denominators={'E':contract['E'],'F':contract['F'],'memory':contract['memory_causality']},
        counts=dict(tot),shanghai_close_dates=days,technical_issues=issues,terminations=reasons,
        gpu_release_assets=len(assets),release_bytes=sum(a['size'] for a in assets),resource=pool,
        latest_native_clocks=streams[:25],distinct_runtime_commits=sorted({r['source_commit'] for r in manifests}),
        admitted_manifests=[dict(id=r['id'],source=r['source_commit'][:12],deps=r.get('deps',[])) for r in manifests],
        held_sources=read(WORK/'held-sources.json') if (WORK/'held-sources.json').exists() else {},
        release_registration=read(WORK/'registration-state.json') if (WORK/'registration-state.json').exists() else 'development_open',
        jobs=results)

def describe(idx):
    at=idx['sampled'];day=at[:10];t=idx['counts'];d=idx['shanghai_close_dates'].get(day,{})
    title=f'#### {day} {at[11:16]} 上海 · W63 仿真'
    fingerprint=hashlib.sha256(json.dumps([day,idx['counts'],idx['gpu_release_assets'],idx['release_registration']],sort_keys=True).encode()).hexdigest()[:12]
    event=f'{day.replace("-","")}/w63/{fingerprint}'
    n=lambda k:t.get(k,0)
    res=idx['resource']['resources'];cl=idx['latest_native_clocks']
    log=['',title,'',f'事件 ID `{event}`。D57 从 `de6eb624` 整合，逐任务冻结源码见[W63 运行索引](../{REL.as_posix()}/index.json)。检验源足受载后、释放前的决策能否改变异足执行及物理代价。','',
      f'按原件闭合归日，当天新增 {json.dumps(d,ensure_ascii=False,sort_keys=True)}。累计 B 已闭合真实查询 {n("B_physical_queries_closed")}；D 新原路线回合 {n("D_original_new_episodes")}，独立复用 W62 原对照 {n("D_exact_old_comparators")}。E 优化器正式使用 {n("E_formal_used")}/204800；F 正式 {n("F_formal_pair")}/480 对，实际查询 {n("F_formal_query")}/960。进行中的物理时钟、开发回放和技术中断另列。','',
      f'材料柱原生积分累计 {n("material_column_integration_steps")} 步；GPU 同信息前瞻输出 {n("gpu_coupon_forecasts")} 个。对 24 条已有 5 kHz 轨迹的新半马尔可夫奖励核算共 {n("historical_5kHz_rows_replayed")} 行。这些量单列。','',
      '容量按原件实测估算：仅 F 查询和 E 的 950 条曲线/评价分别约 543、193 GiB，未计前序、正式训练、原资格和视频；现有 D57 单卷不能容纳全轮原件。已经核验的原件继续保留，写盘承诺不足的作业等待新增可用容量。','',
      f'现场共享池占用 {len(idx["resource"]["shared_locked_slots"])} 槽，W63 准入宽度 {idx["resource"]["width"]}，CPU {res["total_cpu_cores"]:.1f}/{res["quota_cores"]:.0f} 核，可用 RAM {res["available_ram_gib"]:.1f} GiB，GPU {res["gpu_util_percent"]}%、空闲显存 {res["free_gpu_mib"]} MiB，scratch {res["scratch_free_gib"]:.1f} GiB。已提交 {idx["resource"]["states"].get("submitted",0)} 张票据；其余依租约、原件或开发证据接续。','',
      f'技术中断/准入前撤回的票据累计 {len(idx["technical_issues"])}，按身份和最后物理时刻保留。D 第一版在约 2.05 s 原生检查点中断。固定格与动态足印前序的几何差异保留在原分母。同信息条件、硬界或执行通路不齐的任务保留未运行。','',
      f'原日志由 `work/w63/jobs/<id>/` 和 D 的 `work/w63/d-original/` 定位。逐项 size、SHA-256 和下载地址见索引，整组已核验资产 {idx["gpu_release_assets"]} 项、{idx["release_bytes"]} 字节。[D57 直传原件]({BASE}/releases/tag/w63-simulation-originals-001)。']
    if cl:log+=['',f'最近写入的原物理时钟 `{cl[0]["path"]}`，仿真 {cl[0]["sim_clock_s"]:.4f} s。']
    log+=['','视频 PTS 以各成片实测时间轴和原事件对齐，未成片条目标为待核。文献中采用了接触时机权限、同矩阵投影和耗散谱约束，GPU 批处理仅用于该批量工作负载。后继从冻结的同名任务回执恢复，已提交的 worker 继续使用其各自源码。','']
    return event,'\n'.join(log)

def commit_record():
    idx=snapshot(); event,block=describe(idx);date=idx['sampled'][:10]
    last=WORK/'journal-last.json';prev=read(last) if last.exists() else {}
    n=len(idx['jobs']);assets=idx['gpu_release_assets']
    mark=[date,n//24,assets//15,idx['release_registration'],bool(assets),bool(idx['counts'].get('D_original_new_episodes')),bool(idx['counts'].get('F_formal_pair')),bool(idx['counts'].get('E_formal_used'))]
    if prev.get('mark')==mark:return
    remote=git(J,'ls-remote','origin','refs/heads/main').split()[0]
    if subprocess.run(['git','-C',str(J),'cat-file','-e',remote+'^{commit}'],capture_output=True).returncode:
        git(J,'fetch','--no-tags','origin','refs/heads/main')
    git(J,'rebase',remote)
    doc=J/'docs/S1_DAILY_WORKLOG.md'
    body=doc.read_text()
    if event not in body:
        marker='<!-- W62 Shanghai events begin -->'
        body=body.replace(marker,block+'\n'+marker,1) if marker in body else body+'\n'+block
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
    while True:
        try:commit_record()
        except (OSError,subprocess.CalledProcessError,ValueError) as e:
            print(now(),type(e).__name__,getattr(e,'output',str(e))[-1200:],flush=True)
        time.sleep(30)
if __name__=='__main__':main()
