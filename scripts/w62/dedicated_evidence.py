"""Link dedicated GPU and physical capacity receipts into the single Shanghai daily worklog."""
import hashlib
import json


def evidence(compact):
    p=compact/'operations/dedicated-capacity.json'
    if not p.exists():return {}
    d=json.loads(p.read_text());records={}
    def add(key,values,text):
        sig=hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()
        records[key]=dict(path=p.relative_to(compact).as_posix(),sha256=sig,text=text)
    w=d['qualified_clock_windows'];r=d['initial_18_comparison']
    add('dedicated/physics',[d['current_target_at_event'],d['actual_peak_occupied'],d['accepted'],sorted(w),r['raw_rate_ratio']],
        f"专用 GPU 扩容后，共享物理池实占峰值 {d['actual_peak_occupied']} 槽，已有吞吐证据的档位至 {d['accepted']} 槽，当前准入目标 {d['current_target_at_event']}。"
        f"同一原生时钟按真实文件去重，16、18 槽满载窗口分别实测 {w['16']['physical_s_per_wall_s']:.3f}、{w['18']['physical_s_per_wall_s']:.3f} 仿真秒/墙秒，原始总吞吐变化 {(r['raw_rate_ratio']-1)*100:+.1f}%。"
        "两路采集继续一次锁定两槽，所有已在运行的控制器与训练头按原身份完成。")
    measured=[v for v in d['E'] if v.get('matched_speedup')]
    if measured:
        v=max(measured,key=lambda x:x['events'])
        add('dedicated/E',[v['stage'],v['events'],v['anchors'],v['peak_B'],v['matched_speedup']],
            f"E 执行响应在 {v['events']:,} 条真实训练事件上拟合，用 {v['anchors']} 个已有原生正负分支起点检验。"
            f"同一留出折的双线程 CPU 为 {v['cpu_s']:.3f} s，CUDA 为 {v['gpu_s']:.3f} s，显存实际峰值 {v['peak_B']/2**30:.2f} GiB。"
            "独立比较器将响应算子交给原策略优化步骤，正式训练样本和更新继续按原台账入账。")
    c=d['CF']
    if c.get('same_device_comparisons'):
        v=c['same_device_comparisons'];add('dedicated/CF',[c['computed_programs_including_native_checks'],len(v)],
            f"C/F 在已有真实支撑与关节/接触状态上累计计算 {c['computed_programs_including_native_checks']:,} 个约束程序，检验原生接触与释放两种模式。"
            f"相同输入的两组有限迭代 CUDA 与双线程 CPU 相比，端到端求解用时比分别为 {v[0]['elapsed_speedup']:.1f} 和 {v[1]['elapsed_speedup']:.1f} 倍。两者均单列共同矩阵装配时间。物理收益仍按相同前序的真实任务成败与成本评价。")
    if d.get('archive',{}).get('batches'):
        a=d['archive'];add('dedicated/disk',a,
           f"已完成的 B×D 原路线按同阶段四组合保留摘要，H 回读和源身份复核后，编号时序文件 {a['removed']:,} 项实际释放 {a['freed_B']:,} B。原路径上的模型、轨迹总表和下一阶段资格文件继续可读。")
    sample=d.get('E_sampling',{})
    reg=sample.get('registration',{})
    target=reg.get('preferred_active_E_collectors')
    if target:
        v=sample.get('current_registration_window',{})
        note=(f"E 优先安排 {target} 个真实采集器，{target//2} 个独立策略头各原子取得 A/B 两槽；"
              f"每个头按自己的 A/B 各 128 个闭合事件更新。配置生效于 {reg.get('at','')}。")
        if v:
            note+=(f"本次设置后的同段实测为 {v['from_shanghai']} 至 {v['to_shanghai']}，"
                   f"{v['confirmed_collectors']} 个 PID 的物理时钟和事件数均增长，合计新增 {v['newly_closed_events_in_observed_streams']} 个闭合事件。")
        add('dedicated/collectors',[target,reg.get('at'),v],note)
    cache=compact/'operations/formal-m1-cache/first-live-sampling.json'
    if cache.is_file():
        v=json.loads(cache.read_text())
        ids=[v['raw_clock_to'][c]['pid'] for c in ('A','B')]
        hits=[v['raw_clock_to'][c]['impl']['cache_hits'] for c in ('A','B')]
        text=(f"{v['job']} 的两个原生采集器 PID {ids[0]}、{ids[1]} 已在正式物理中使用 M1 精确材料缓存，"
              f"各自的已记录包命中 {hits[0]}、{hits[1]} 次。两路在 {v['from_shanghai']} 至 {v['to_shanghai']} 均持续推进物理时钟和闭合事件。")
        key='dedicated/formal-M1-cache'
        batch=cache.with_name('first-credited-batch.json')
        if batch.is_file():
            credited=json.loads(batch.read_text())
            text+=f" 首个已完成的新实现更新为 {credited['job']}，实际入训 {credited['used']} 条，正式物理 {credited['physical_steps']} 子步。"
        records[key]=dict(path=cache.relative_to(compact).as_posix(),sha256=hashlib.sha256(text.encode()).hexdigest(),text=text)
    for name, label in (("first-encoding", "F 冻结任务"), ("first-E-curve", "E 正式学习曲线")):
        receipt = compact / "operations/formal-gpu-media" / (name + ".json")
        if receipt.is_file():
            clip = json.loads(receipt.read_text())
            stream = clip["stream"]
            text = (f"{label} {clip['job']} 使用 {clip['encoder']} 编码 {stream['nb_frames']} 帧，"
                    f"片长 {float(stream['duration']):.2f} 秒，取帧和编码共耗时 {clip['wall_s_including_frame_production']:.2f} 秒。")
            if clip.get("asset"):
                text += f" GitHub 已接收 {clip['asset']['size']:,} 字节的正式原件包。"
            records["dedicated/media/" + name] = dict(path=receipt.relative_to(compact).as_posix(),
                sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(), text=text)
    buffer = compact / "operations/formal-m1-cache/substep-buffer-live.json"
    if buffer.is_file():
        v = json.loads(buffer.read_bytes())
        blocks = [b for case in v["cases"].values() for b in case["blocks"]]
        rows = sum(b["shape"][0] for b in blocks)
        text = (f"{v['lease']} 的 A/B 两路在正式采样中使用连续 float32 记录缓冲区。"
                f"核验的 {len(blocks)} 个已封口 NPZ 共保存 {rows:,} 个 5 kHz 物理子步，每步 {blocks[0]['shape'][1]} 列。")
        records["dedicated/substep-recording"] = dict(path=buffer.relative_to(compact).as_posix(),
            sha256=hashlib.sha256(buffer.read_bytes()).hexdigest(), text=text)
    early = compact / "learning/w62-e-b0-execution-v1/runs/93c793039076/first-sealed-native-material.json"
    if early.is_file():
        proof = json.loads(early.read_bytes())
        text = (f"冻结评估 {proof['lease']} 的首个已封口材料分包取得 GitHub 签收，"
                f"大小 {proof['asset']['size']:,} 字节。整案仍按其物理、视频与完整清单分别入账。")
        records["dedicated/early-native-originals"] = dict(path=early.relative_to(compact).as_posix(),
            sha256=hashlib.sha256(early.read_bytes()).hexdigest(), text=text)
    official = compact / "operations/completion-target/official-afternoon-acceleration.json"
    if official.is_file():
        update = json.loads(official.read_bytes())
        records["dedicated/official-delivery"] = dict(path=official.relative_to(compact).as_posix(),
            sha256=hashlib.sha256(official.read_bytes()).hexdigest(), text=update["worklog"])
    target = compact / "operations/completion-target/d57-execution.json"
    if target.is_file():
        rollout = json.loads(target.read_bytes())
        records["dedicated/completion-target"] = dict(path=target.relative_to(compact).as_posix(),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(), text=rollout["worklog"])
    acceleration = compact / "operations/formal-gpu-material/production-summary.json"
    if acceleration.is_file():
        measurement = json.loads(acceleration.read_bytes())
        records["dedicated/material-archive"] = dict(path=acceleration.relative_to(compact).as_posix(),
            sha256=hashlib.sha256(acceleration.read_bytes()).hexdigest(), text=measurement["worklog"])
    throughput = compact / "operations/dedicated-physics/production-throughput.json"
    if throughput.is_file():
        v = json.loads(throughput.read_text())
        records["dedicated/production-throughput"] = dict(path=throughput.relative_to(compact).as_posix(),
            sha256=hashlib.sha256(throughput.read_bytes()).hexdigest(), text=v["worklog"])
    return records


def delivery_state(compact,base,terminal,run):
    """Close only officially earned GPU inputs after each immutable original is acknowledged."""
    directory=compact/'operations/dedicated-gpu/delivery'
    registered=(compact/'operations/dedicated-capacity.json').is_file()
    if not registered:return dict(registered=False,settled=True)
    assets={p.stem for p in directory.glob('*.json') if json.loads(p.read_text()).get('status')=='verified'}
    if not terminal:return dict(registered=True,settled=False,state='registered_physics_or_learning_still_open',delivered_groups=len(assets))
    expected={'w62-dedicated-E-response-matched-01024','w62-dedicated-E-response-earned-02048-initial','w62-dedicated-D-observer-and-QP-witnesses'}
    er=base.parent/'MCP-RL-w62-learning/work/w62/snapshots/93c793039076/work/w62/learning/w62-e-b0-execution-v1'
    final=json.loads((er/'current-counters.json').read_text())
    used=min(v['used'] for v in final['heads'].values())
    for n in (2048,4096,8192):
        if used<n:continue
        name=f'matched-{n:05d}'
        expected.add('w62-dedicated-E-response-'+name)
        if n>=4096:
            expected.update(f'w62-dedicated-E-large-{name}-{seed}' for seed in (6201,6202,6203))
    missing=[]
    if run and run.name=='w62-f16-world-response-v4':
        from collections import Counter
        counts=Counter()
        for p in run.glob('*/*/*/outcome.json'):
            r=json.loads(p.read_text())
            if r.get('status')!='complete' or r['phase'] not in ('train','development'):continue
            key='development' if r['phase']=='development' else f"round-{r['index']:02d}"
            counts['w62-dedicated-CF-'+key]+=1
        for name,n in counts.items():
            expected.add(name)
            path=directory/(name+'.json')
            if path.exists() and json.loads(path.read_text())['metadata']['physical_fork_pairs']!=n:missing.append(name+' (case coverage)')
    missing+=sorted(expected-assets)
    return dict(registered=True,settled=not missing,state='settled' if not missing else 'publishing_earned_development',
                delivered_groups=len(assets),missing=missing)
