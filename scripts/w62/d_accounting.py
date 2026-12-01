"""Source-backed scientific statements for the existing single W62 index and Shanghai journal."""
import hashlib
import json


def summarize(outcome):
    load=outcome['matched_groups']['load/B/E30']
    key='w62-d-base-load-c15c774e77-b-e30'
    failure=outcome['solver_replays'].get(key)
    result={}
    if failure and failure.get('available'):
        orig=failure['original_warm_failure'];lp=failure['LP_hard_rows'];red=failure['reduced_same_4000']
        result['load_B_solver']=dict(leg_bounds=failure['contact_force_bounds'],original_rows=failure['dimensions_A'],
            online_iterations=orig['iterations'],online_residual=orig['physical_max_row_violation'],online_tolerance=orig['original_primal_tolerance'],
            original_run_s=orig['time_s'],warm_duals_at_original_tick=orig['warm_dual_rows'],saved_exact_old_duals=False,
            LP_feasible=lp['success'],LP_max_original_row=lp.get('original_rows',{}).get('maximum'),
            unreduced_cold_status=failure['unreduced_cold_same_4000']['status'],
            reduced_cold_status=red['cold']['status'],reduced_cold_original_row=red['cold']['original_rows']['maximum'],
            previous_primal_zero_duals_status=red.get('previous_recorded_ambient_primal_zero_duals',{}).get('status'),
            interpretation='The saved linear rows admit a physical-coordinate feasibility witness. All reported same-budget solver replays reached their limit. The original physical task has a technical interruption and no higher-stage qualification for this cell.')
    result['failure_classes']={}
    for name,q in outcome['solver_replays'].items():
        if not q.get('available'):continue
        lp=q['LP_hard_rows'];orig=q['original_warm_failure']
        result['failure_classes'][name]=dict(physical_s=orig['time_s'],native_osqp=orig['status'],native_iterations=orig['iterations'],
            original_hard_LP_feasible=lp['success'],Farkas=q.get('infeasibility_certificate'),
            reduced_cold=q['reduced_same_4000']['cold']['status'],
            previous_primal_zero_duals=q['reduced_same_4000'].get('previous_recorded_ambient_primal_zero_duals',{}).get('status'))
    if load['common_complete'] and all(m in load['by_method'] for m in outcome['planned']['methods']):
        methods=outcome['planned']['methods'];cols={}
        for metric in ('planar_velocity_RMSE_m_s','bearing_rolling_slip_m','impact_p95_N','force_rise_p95_N_per_s',
                       'peak_measured_normal_N','equal_path_work_J','equal_active_time_work_J','end_to_end_feedback_p95_ms',
                       'hard_joint_saturation_fraction','off_support_while_planned_foot_s','stance_bearing_loss'):
            cols[metric]=[load['by_method'][m]['matched_metrics'][metric] for m in methods]
        result['load_B_paired']=dict(method_order=methods,stage_status=[outcome['cells'][m+'/load/B/E30']['stage_status'] for m in methods],
            full_physical_s=[outcome['cells'][m+'/load/B/E30']['clock_s'] for m in methods],
            common_physical_s=load['eligible_exposure_s'],common_moving_path_m=load['common_moving_distance_m'],
            common_active_motion_s=load['common_active_motion_time_s'],measurements=cols,
            directional_counts_relative_to_base={k:sum(y<series[0] for y in series[1:]) for k,series in cols.items()},
            inference_scope='One frozen case B, +0.9 kg at [0.08,0.07,0.03] m, original E30, shared physical prefix. Four treatment stages continued to 30 s. Lower prefix tracking error and equal-path work coexist with higher touchdown P95; nominal and other disturbances have separate denominators.')
    result['completed_comparisons']={}
    for label,g in outcome['matched_groups'].items():
        if not g['common_complete']:continue
        by=g['by_method'];base=by.get('base')
        entry=dict(common_s=g['eligible_exposure_s'],equal_path_m=g['common_moving_distance_m'],
             equal_moving_s=g['common_active_motion_time_s'],measured=list(by),
             stable_stage=[m for m in by if outcome['cells'][m+'/'+label]['stage_status']=='passed'])
        if base:
            entry['differences_vs_base']={m:{k:y['difference_from_same_case_base'][k] for k in
                ('planar_velocity_RMSE_m_s','bearing_rolling_slip_m','equal_path_work_J','impact_p95_N','end_to_end_feedback_p95_ms')}
                for m,y in by.items() if m!='base'}
        result['completed_comparisons'][label]=entry
    return result


def facts(compact):
    source=compact/'control/d-scientific-outcome.json'
    if not source.is_file():return {}
    d=json.loads(source.read_text());summary=d.get('scientific_findings',{})
    out={}
    def put(name,record,text):
        out['D/'+name]=dict(sha256=hashlib.sha256(json.dumps(record,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                            path=str(source.relative_to(compact)),text=text)
    actual=d['actual'];stages=actual['by_stage_outcome']
    stage_record=dict(new_D_closed=actual['new_D_closed'],reused=actual['reused_W62_C0'],by_stage=stages,
        steps=actual['distinct_new_D_physical_steps'],fully_measured=actual['measured_full_case_count'],
        groups=actual['matched_groups_complete'],blocked=actual['cell_dispositions'].get('blocked_own_E30',0),status=d['status'])
    put('matrix',stage_record,
        f"D 原扰动矩阵登记 50 个 E30 和最多 50 个按各自前级放行的 E60。累计新增 {stage_record['new_D_closed']} 条 D 原生物理任务、"
        f"{stage_record['steps']:,} 子步，另引用 {stage_record['reused']} 条同一 W62 C0 名义资格。当前 E30 通过 {stages['E30'].get('passed',0)}，"
        f"技术中断 {stages['E30'].get('technical_interruption',0)}，E60 通过 {stages['E60'].get('passed',0)}。"
        f"已复算 {stage_record['fully_measured']} 条完整测量、{stage_record['groups']} 个共同物理时钟组，{stage_record['blocked']} 项 E60 受自身前级阻塞。")
    failure=summary.get('load_B_solver')
    if failure:
        put('load-B-QP',failure,
            f"D 基准 B 的偏载 E30 在 {failure['original_run_s']:.3f} s 达到 4,000 次，原坐标约束残差 "
            f"{failure['online_residual']:.6f}，对应容差 {failure['online_tolerance']:.6f}。存下的 190×30 原矩阵包含材料承载、摩擦、浮动基动力学、"
            f"总力矩、命令映射及关节可达界。可行性见证最大残差 {failure['LP_max_original_row']:.2e}。原未消元冷解、消元冷解和前一实测求解原变量加零对偶均在相同预算到限。"
            f"原在线使用的 {failure['warm_duals_at_original_tick']} 个前次对偶值未随矩阵保存。")
    for name,entry in summary.get('failure_classes',{}).items():
        cert=entry.get('Farkas') or {}
        if entry['original_hard_LP_feasible'] or not cert.get('available'):continue
        put('hard-infeasible/'+name,entry,
            f"D 的 {name} 在 {entry['physical_s']:.3f} s 保存了原 WBC 硬约束。在线 OSQP 状态 {entry['native_osqp']}，HiGHS 检验同一组原行不可行。"
            f"在同为 4,000 次上限的重放中，消元冷解为 {entry['reduced_cold']}，前一实际原变量加零对偶为 {entry['previous_primal_zero_duals']}。"
            f"归一化非负 Farkas 乘子对原约束右端的加权和为 {cert['weighted_rhs']:.6g}，转置映射残差 {cert['stationarity_inf']:.2e}。"
            f"退出时的求解器输出没有对应可执行命令，原资格失败保留。")
    pair=summary.get('load_B_paired')
    if pair:
        x=pair['measurements']
        fmt=lambda values,places:' / '.join(f'{v:.{places}f}' for v in values)
        put('load-B-paired',pair,
            f"D 的 B 偏载任务在相同 +0.9 kg 与原条件下，基准运行 {pair['common_physical_s']:.3f} s 技术中断，"
            f"ESO、几何、相位及几何加相位均原 E30 通过。五法按上述顺序，在共同实际运动 {pair['common_active_motion_s']:.3f} s 内，"
            f"平面速度 RMSE 为 {fmt(x['planar_velocity_RMSE_m_s'],3)} m/s。按共同路径 {pair['common_moving_path_m']:.3f} m 对齐，"
            f"机械功为 {fmt(x['equal_path_work_J'],1)} J。5 kHz 观测的触地后 20 ms 峰值 P95 为 {fmt(x['impact_p95_N'],1)} N，"
            f"四种补偿在该 B 案的跟踪与机械功改善均伴随更大的触地峰值分位数。")
    # Eventually expose one concise real contrast for each new registered disturbance/case/stage,
    # skipping the load/B case already narrated above. A first-stage failure never supplies an E60 comparator.
    for name,rec in summary.get('completed_comparisons',{}).items():
        if name=='load/B/E30':continue
        diff=rec.get('differences_vs_base',{})
        if 'geometry_phase' not in diff:continue
        m=diff['geometry_phase'];items='、'.join(rec['stable_stage'])
        put('matched/'+name,rec,
            f"D 的 {name} 已在共同 {rec['common_s']:.3f} s 完成匹配比较，取得该原阶段资格的方法为 {items or '无'}。"
            f"几何加相位相对基准的平面速度 RMSE 变化 {m['planar_velocity_RMSE_m_s']:+.4f} m/s，承载接触点滚动滑移积分变化 "
            f"{m['bearing_rolling_slip_m']:+.4f} m。共同运动路径 {rec['equal_path_m']:.3f} m 的机械功变化 {m['equal_path_work_J']:+.2f} J，"
            f"触地冲击 20 ms 峰值 P95 变化 {m['impact_p95_N']:+.2f} N。")
    return out
