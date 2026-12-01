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
    return records
