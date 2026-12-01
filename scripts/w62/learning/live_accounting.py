"""Join E acquisition and optimizer ledgers at the observed Shanghai boundaries."""
from collections import Counter,defaultdict
from datetime import datetime,timedelta
import hashlib
import json

from .counts import counts

REVISION="w62-independent-acquisition-and-optimizer-v1"


def read(p):
    return json.loads(p.read_text())


def metrics(item):
    f=item["formal"]
    native=item["native"]
    original=[r for r in native if r["id"].rsplit("-",2)[-2] in ("e30","e60","e300","e600")]
    corrected=[r for r in original if r.get("evaluator")=="w62-e-r12-original-continuous-v2" or
               "-continuous-v2-" in r["id"] or "-v032-" in r["id"]]
    history_windows=[r for r in native if r not in original]
    legacy_controls=[r for r in history_windows if r["id"].startswith(("w62-e-final-zero-actor-","w62-e-final-fixed-b0-"))]
    legacy=[r for r in history_windows if r not in legacy_controls]
    new=item["reachable"]
    all_curves=item.get("curves",[])
    control_curves=[r for r in all_curves if r["id"].startswith(("w62-e-curve-zero-actor-","w62-e-curve-fixed-b0-"))]
    curves=[r for r in all_curves if r not in control_curves]
    return Counter(dict(E_requested=f["requested"],E_observed=f["closed"],E_closed=f["closed"],E_real_used=f["used"],
        E_excluded=f.get("settled_excluded",f["failed_batch_excluded"]),E_batches_updated=f["updates"],
        E_actor_steps=f["actor_accepted"],E_critic_updates=f["critic_updates"],E_training_substeps=f["physical_steps_lower_bound"],
        E_collector_batches_released=f["released_batches"],E_secant_substeps=f["geometry_extra_steps"],
        E_8192=sum(r["used"]==8192 for r in item["heads"].values()),
        E_original_evaluation_substeps=sum(r["steps"] or 0 for r in original),
        E_original_evaluations_closed=sum(r["status"]!="running_lower_bound" for r in original),
        E_original_corrected_staged_substeps=sum(r["steps"] or 0 for r in corrected),
        E_original_corrected_stages_closed=sum(r["status"]!="running_lower_bound" for r in corrected),
        E_original_corrected_stages_passed=sum(r["status"]=="passed" for r in corrected),
        E_legacy_mechanism_substeps=sum(r["steps"] or 0 for r in legacy),E_legacy_windows_closed=sum(r["status"]!="running_lower_bound" for r in legacy),
        E_control_legacy_substeps=sum(r["steps"] or 0 for r in legacy_controls),
        E_control_legacy_windows_closed=sum(r["status"]!="running_lower_bound" for r in legacy_controls),
        E_curve_substeps=sum(r["steps"] or 0 for r in curves),E_curve_episodes_closed=sum(r["status"]!="running_lower_bound" for r in curves),
        E_control_curve_substeps=sum(r["steps"] or 0 for r in control_curves),
        E_control_curve_episodes_closed=sum(r["status"]!="running_lower_bound" for r in control_curves),
        E_reachable_support_substeps=sum(r["support_steps"] for r in new),E_reachable_query_substeps=sum(r["query_steps"] for r in new),
        E_reachable_queries_closed=sum(r["completed_queries"] for r in new),E_reachable_successes=sum(r["successes"] for r in new),
        E_development_substeps=item["six_mode_development_steps"],E_development_secant_substeps=item["additional_development_response_steps"],
        E_release_margin_development_substeps=item.get("additional_release_margin_steps",0)))


def live(compact,learning):
    actual,daily=Counter(),defaultdict(Counter)
    identities={}
    for directory in sorted((compact/"learning").glob("*/runs/*")):
        if not (directory/"formal-freeze.json").is_file():continue
        runtime=directory.name
        # Query only the registered immutable training runtime. Never count the helper/evaluator checkouts as new heads.
        result=counts(runtime,learning)
        total=metrics(result);actual.update(total)
        prev=Counter()
        boundaries=[]
        for p in sorted(directory.glob("counters-at-????????T000000.json")):
            at=read(p)
            source_day=datetime.fromisoformat(at["observation_start_shanghai"]).date()
            end=metrics(at); delta=Counter(end);delta.subtract(prev)
            daily[(source_day-timedelta(days=1)).isoformat()].update(delta)
            prev=end
            boundaries.append(dict(path=str(p.relative_to(compact)),clock=at["observation_start_shanghai"]))
        delta=Counter(total);delta.subtract(prev)
        daily[datetime.fromisoformat(result["observation_start_shanghai"]).date().isoformat()].update(delta)
        identities[runtime]=dict(observation_start=result["observation_start_shanghai"],observation_end=result["observation_end_shanghai"],
            day_boundaries=boundaries,formal=result["formal"],heads=result["heads"],native=result["native"],
            reachable=result["reachable"],curves=result.get("curves",[]),legacy_mechanism=result.get("legacy_mechanism",{}),additional_legacy_controls=result.get("additional_legacy_controls",{}))
    return actual,daily,identities


def science(compact):
    facts={}
    def put(key,path,message,record=None):
        payload=path.read_bytes() if record is None else json.dumps(record,sort_keys=True,ensure_ascii=False).encode()
        facts[key]=dict(path=str(path.relative_to(compact)),sha256=hashlib.sha256(payload).hexdigest(),text=message)
    for directory in sorted((compact/"learning").glob("*/runs/*")):
        tag=directory.name
        p=directory/"first-real-update-matrix.json"
        if p.exists():
            d=read(p);s=d["totals"]
            put(tag+"/first-matrix",p,f"E 的五法与三学习种子均已完成首批。{d['updates']} 个正式头各实际使用 {d['used_per_head']} 个独立采集的事件，共 {s['used']} 条，接受 actor 更新 {s['actor_steps']} 次、critic 更新 {s['critic_steps']} 次。正式采集 {s['physics_steps']} 个物理步，执行响应分支另有 {s['response_steps']} 步。相同学习种子与 A/B 案例的六组中，五法各自完整轨迹的文件摘要均一致。")
        p=directory/"post-first-update-execution.json"
        if p.exists():
            d=read(p);u=d["summary"];force=u["sole_first_transfer_100ms_measured_force_delta_range_N"];wbc=u["sole_first_transfer_100ms_WBC_force_delta_range_N"]
            put(tag+"/post-update-execution",p,f"E-exec 与 E-nominal 各自首批真实更新后，共 {u['matched_physical_prefixes']} 组下一批真实采集具有相同 500 Hz 物理前序、首个因果观测与探索 RNG。"
                f"{u['equal_sampled_first_modes']}/6 的首个离散模式相同，{u['changed_first_SI_action']}/6 的实际发布连续量不同。"
                f"其中 {u['within_sole_first_transfer_at_100ms']} 组的首动作是转移，在双方第二次动作前的 100 ms，WBC 力差范数为 {wbc[0]:.4f} 至 {wbc[1]:.4f} N，"
                f"实测接触力差 {force[0]:.4f} 至 {force[1]:.4f} N。全部 350 ms 值已包含之后发布的动作。此次复用 {d['already_acquired_physical_steps']:,} 个正式训练物理步，新增物理为零。")
        p=directory/"original-staged-route-registration.json"
        if p.exists():
            d=read(p);old=d["previous_original_E300"]
            put(tag+"/original-staged-correction",p,f"E 原资格的四条未训练 E300 均跑满 300 s，共 {sum(e['physics_steps'] for e in old):,} 个物理步。"
                f"此前任务执行器每案只发出一次往返，四案各完成一次合法往返后停留，原评分每案要求五次。"
                f"新身份 {d['evaluator'][:12]} 以原 R12 连续任务执行 E300 的五圈与 E600 的十圈。零 actor、固定 B0 的 A/B 各案均从 E30 出发，实测通过后进入本身份的下一阶段。"
                f"登记前已开始的冻结学习头原路线评价为 {d['trained_original_stages_previously_started']}。")
            facts[tag+"/original-staged-correction"]["measured_day"]=d.get("registered_shanghai","").split("T")[0]
        p=directory/"curve-untrained-reference-registration.json"
        if p.exists():
            setup=read(p)
            put(tag+"/curve-reference-registration",p,f"E 的 A/B 确定性曲线评价另登记零 actor 和固定 B0 的四条同条件参考。"
                f"登记时已有 {len(setup['learned_curve_outcomes_already_available'])} 条学习头曲线终局，"
                f"{len(setup['live_learned_curve_clocks'])} 条已开始真实物理。参考使用同一 93c793039076 采集器及曲线初态，正式训练 used 为零。")
        p=directory/"legacy-public-goal-registration.json"
        if p.exists():
            d=read(p);goals=d["goal_keys"]
            put(tag+"/legacy-goals",p,f"旧十二目标评估器在首个长窗前登记了任务目标接线修正。U1/U2 的原评分地块分别为 {goals['U1']}/{goals['U2']}，"
                f"执行器的既有 B0 输入现接收同一公开目标。登记前已启动旧长窗 {d['legacy_windows_previously_launched']} 条。学习头预登记 {d['learned_windows_registered']} 条，"
                f"零 actor 与固定动作的同条件基线另列 {d['untrained_controls_registered']} 条，修订评估源码 {d['evaluator'][:12]}。")
        p=directory/"legacy-matched-windows.json"
        if p.exists():
            d=read(p);by=d["conditions"]
            for gap,total in d.get("completed_untrained_controls_by_interval",{}).items():
                span="168" if gap=="short" else "288"
                per="、".join(f"{r['case']}/{r['entry']} 为 {r['zero_achieved']}→{r['fixed_achieved']}" for r in total["matched_case_entries"])
                put(tag+"/completed-untrained-legacy/"+gap,p,f"旧十二目标的 {gap} 已完成零 actor 与固定 B0 的全部 {total['full_windows']} 个 {span} s 长窗。"
                    f"各条件采用相同初始机器人与目标，{per}。零 actor 共达成 {total['zero_achieved']}/48 个预登记目标，固定动作 {total['fixed_achieved']}/48，"
                    f"{total['completed_routes']}/8 走完 23 次穿越并稳定返回，{total['all_twelve_and_route']}/8 满足全部十二目标。"
                    f"各目标嵌套在四个配对条件内，属于未训练控制器比较，学习头的 120 窗单列。",record=total)
            for condition,g in by.items():
                v=g["contrasts"].get("fixed-b0-s6201 minus zero-actor-s6201")
                if not v or not v["exact_initial_condition_and_full_window"]:continue
                obs=g["observed"]
                home=sum(bool(obs[k]["home_stable"]) for k in ("fixed-b0-s6201","zero-actor-s6201"))
                put(tag+"/paired-legacy-control/"+condition,p,f"旧十二目标 {condition} 的零 actor 与固定 B0 共完成两个整窗，"
                    f"同一初始机器人、材料、入射与地块，{home}/2 稳定返回。零 actor 达成 {v['reference_achieved']}/12，固定 B0 达成 {v['comparison_achieved']}/12。"
                    f"逐目标固定 B0 新增 {len(v['gained'])} 个、丢失 {len(v['lost'])} 个，两者均达成 {len(v['achieved_in_both'])} 个。",record=v)
        p=directory/"legacy-public-goal-exposure.json"
        if p.exists():
            r=read(p)
            for key,v in r["observed"].items():
                agreement="一致" if v["declared_goal_matches_complete_chain"] else "存在差异"
                put(tag+"/legacy-actual-goal/"+key,p,
                    f"旧十二目标 {key} 的真实终评已在 {v['start_s']:.3f} s 发布并闭合首个事件。评分地块 {v['scored_key']}，"
                    f"B0 目标 {v['configured_B0_world_key']}，实际传入策略与控制器的位置为 {v['controller_target_xy_m']} m。"
                    f"各环节的公开目标{agreement}。",record=v)
        for path in directory.glob("final-evaluation/*/*-physical.json"):
            r=read(path);stage=r.get("stage")
            if r.get("evaluator_identity")=="w62-e-r12-original-continuous-v2":
                legal=r.get("legal_roundtrips") or {}
                hold=r.get("final_hold_s")
                route=f"合法往返 {legal['observed']['completed_roundtrips']}/{legal['required']} 圈。" if legal.get("evidence_available") else ""
                held=f"末端连续稳定 {hold:.3f} s。" if hold is not None else ""
                put(tag+"/staged-original/"+path.stem,path,f"E 修正原路线 {r.get('head')} 的 {r.get('case')} 案 {stage}，"
                    f"实际发出 {r.get('issued_mission')} 任务，仿真 {r.get('physical_s')} s，结果 {r.get('stage_status')}。"+route+held)
            if stage not in ("short","recovered"):continue
            m=r.get("mechanism") or {};targets=m.get("targets",[])
            expected_s=168. if stage=="short" else 288.
            full=r.get("physical_s") is not None and r["physical_s"]>=expected_s-.00021 and r["stage_status"]!="technical_interruption"
            head=r.get("head",path.parent.name)
            label="未训练对照" if head.startswith(("zero-actor-","fixed-b0-")) else "冻结学习头"
            if not full:
                put(tag+"/legacy-incomplete/"+path.stem,path,f"旧协议{label} {head} 的 {r.get('case')} 案 {stage}/{r.get('condition')} 登记结果为 {r.get('stage_status')}，"
                        f"已测仿真时间 {r.get('physical_s')} s。未完成的暴露按原窗口保留。")
                continue
            funnel=Counter()
            for target in targets:
                level="match" if target.get("achieved") else "pair" if target.get("source_target_pairs",0) else "source" if target.get("source_loads",0) else "absent"
                funnel[level]+=1
            put(tag+"/legacy-result/"+path.stem,path,
                f"旧十二目标{label} {head} 在 {r.get('case')} 案 {stage}/{r.get('condition')} 完成 {r['physical_s']:.3f} s，"
                f"身体穿越 {m.get('body_traversals')} 次，稳定回家为{'是' if m.get('home_stable') else '否'}。按原分母 {m.get('achieved')}/{m.get('requested')} 达标。"
                f"其余目标中 {funnel['absent']} 个没有源足加载、{funnel['source']} 个有源足但无对、{funnel['pair']} 个有对仍未达标。")
        p=directory/"initial-target-mode-exposure.json"
        if p.exists():
            d=read(p); selected=[r for r in d["events"] if r["mode"]==2]
            extra=""
            if selected and selected[0].get("committed_swings"):
                e=selected[0];w=e["committed_swings"][0]
                extra=f" 学习种子 {e['seed']} 的 {e['case']} 案在 {e['start_s']:.3f}s 选择目标模式，{w['t']:.3f}s 实际抬足时横向可达余量为 {w['margin_mm'][1]:.3f} mm。"
            put(tag+"/initial-exposure",p,f"E-exec 初始三种子共 {d['n']} 个真实事件。发布预测有 {d['forecast_opportunities']} 次目标可达，其中 {d['selected_target_at_forecast_opportunity']} 次选择目标模式。{d['actual_swings']} 次实际起摆中触发目标导引 {d['actual_target_guided_swings']} 次。"+extra)
        contrasts=sorted((directory/"first-updates").glob("e-exec-vs-nominal-s*.json"))
        if len(contrasts)==3:
            ds=[read(f) for f in contrasts]
            ratios=[100*d["difference_relative_to_reference_norm"] for d in ds]
            put(tag+"/execution-geometry",contrasts[-1],f"相同初始参数、真实事件与新 critic 下，三种子的 E-exec 相对 E-nominal 实际 actor 参数更新差为名义步范数的 {min(ratios):.2f}% 至 {max(ratios):.2f}%。三个头分别在首批 256 个已观测状态上的贪心模式变化均为零。实际任务收益仍待冻结评价。")
        for p in directory.glob("reachable-evaluation/*/untrained-matched-controls.json"):
            d=read(p)
            put(tag+"/reachable-controls/"+p.parent.name,p,f"零 actor 和固定 B0 在两个独立材料及入射实例上完成 {d['actual_queries']} 次 16 秒历史查询，{d['completed_routes']} 次走完路线返回，按各案预登记间隔共 {d['primary_mechanism_matches']} 次匹配。四组共同前序共 {d['shared_support_steps']} 个物理步，干预查询 {d['total_query_physics_steps']} 步。每个实例内三种历史干预的 500 Hz 机器人、接触和命令轨迹逐字节一致。")
        p=directory/"first-matrix-resource-measurement.json"
        if p.exists():
            d=read(p);stream=d["observed_robot_stream_overlap"];hw=d["shared_cgroup_and_GPU"]
            put(tag+"/resource-overlap",p,f"E 首批 30 条真实采集共 {d['simulated_total_s']:.2f} 模拟秒，首个双槽准入至最后一组释放经过 {d['lease_overlap']['elapsed_s']:.1f} 墙秒。E 采集合计 {d['E_sim_s_per_end_to_end_wall_s']:.4f} 模拟秒/墙秒。按各机器人实际时钟计，采集流峰值并行 {stream['peak']} 条，平均 {stream['mean_concurrent_including_idle']:.2f} 条。采集进程实耗平均 {d['mean_E_collector_cores_over_matched_matrix_span']:.2f} 核，同期共享 cgroup 的中位用量 {hw['total_cpu_cores']['median']:.2f}/25 核。期间槽宽和其他项目负载共同变化。")
        p=directory/"raw-publication-cadence.json"
        if p.exists():
            d=read(p);hw=d.get("observed_spare_CPU_and_nonpositive_unclaimed_disk")
            reason=""
            if hw:
                reason=(f"采样 {hw['at']} 显示已占 {hw['occupied']}/{hw['width']} 槽，CPU 实耗 {hw['measured_cpu_cores']:.2f}/25 核。"
                        f"扣除已占槽的写盘承诺和其他项目 {hw['other_project_fixed_disk_floor_GiB']:.0f} GiB 余量，剩余 {hw['remaining_after_claims_GiB']:.2f} GiB。")
            put(tag+"/early-raw-transport",p,f"E 在 {d['head_count']} 个已使用 1,024 条事件的头中实点 {d['eligible_files']:,} 个封存原件、{d['eligible_logical_bytes']:,} 逻辑字节。"
                +reason+"原件从 D57 分段直传，逐件 GitHub 及 H 核验后才可释放源路径。正式曲线固定在 2,048、4,096、8,192 个入训事件。")
        early_assets=[read(file) for file in sorted((directory/"delivery").glob("*-closed-rollouts.json"))]
        sealed=[v for v in early_assets if v.get("status")=="verified"]
        owner_H=compact/"control/storage/e-closed-raw.json"
        if sealed and owner_H.exists():
            hf=read(owner_H);freed=[r for r in hf.get("groups",[]) if "-closed-rollouts-" in r["label"]]
            proof=dict(blocks=len(sealed),assets=sum(len(v["assets"]) for v in sealed),
                release_bytes=sum(a["size"] for v in sealed for a in v["assets"]),H_groups=len(freed),
                H_paths=sum(r["H_verified_files"] for r in freed),H_logical=sum(r["H_logical_bytes"] for r in freed),
                D57_released=sum(r["D57_freed_bytes"] for r in freed))
            put(tag+"/verified-intermediate-transport",owner_H,f"E 已按真实进度交付 {proof['blocks']} 个中间原件块、"
                f"{proof['assets']} 个 GitHub 资产，共 {proof['release_bytes']:,} 字节。H 已核 {proof['H_groups']} 个目录、"
                f"{proof['H_paths']:,} 个原路径和 {proof['H_logical']:,} 逻辑字节，D57 源侧实际释放 {proof['D57_released']:,} 字节。"
                "这些传输增加的正式训练样本和曲线评价均为零。",record=proof)
        p=directory/"first-physics-delivery.json"
        if p.exists():
            d=read(p)
            put(tag+"/raw-delivery",p,f"首批 E 的 {d['paths_count']} 个原始路径合计 {d['logical_bytes']} 逻辑字节，经 SHA-256 映射到 {d['unique_payload_count']} 份唯一内容，合计 {d['unique_payload_bytes']} 字节。执行端已直传并核验三份 Release 分包，清单保留每个独立运行的原路径与恢复办法。")
        p=directory/"release-margin-development.json"
        if p.exists():
            d=read(p);branches=d["branches"]
            completed=[r for r in branches if r["reason"]=="response_window"]
            guided=[r for r in completed if r.get("first_RR_swing") and r["first_RR_swing"].get("guided")]
            put(tag+"/release-margin",p,f"冻结的目标边界复放在实际事件 {d['source_event']} 比较普通/目标转移与释放时长正负扰动。{len(completed)}/{len(branches)} 个分支完成规定的 350 ms 响应，首次 RR 起摆实际导引 {len(guided)} 次。开发新增 {d['new_physical_steps']} 个物理步，其中 {d['prefix_physical_steps']} 步为真实前缀，正式 used 增量为零。")
        p=directory/"curve-matched-controls.json"
        if p.is_file():
            observations=read(p)["comparisons"];combined={}
            for key,cell in observations.items():
                arms=cell["vs"]
                if set(arms)!={"zero-actor-s6201","fixed-b0-s6201"}:continue
                if not all(v["matched_task_and_observation"] and "learned_minus_reference_original_event_return" in v for v in arms.values()):continue
                combined.setdefault((cell["head"],cell["used"]),{})[cell["case"]]=arms
            for (head,node),cases in combined.items():
                if set(cases)!={"A","B"}:continue
                phrases=[]
                for case,arms in sorted(cases.items()):
                    zero,fixed=arms["zero-actor-s6201"],arms["fixed-b0-s6201"]
                    r=zero["learned"]
                    routes="/".join(str(int(bool(v["task_success"]))) for v in (r,zero["reference"],fixed["reference"]))
                    phrases.append(f"{case} 案学习头、零 actor、固定 B0 的达成分别为 {routes}，原事件回报依次为 "
                        f"{r['original_event_return']:.4f}/{zero['reference']['original_event_return']:.4f}/{fixed['reference']['original_event_return']:.4f}")
                put(tag+"/matched-curve-result/"+head+"/"+str(node),p,f"{head} 在 {node:,} 实际入训事件的冻结检查点评价与两种未训练参考使用相同模型、初态与首次决策观测。"
                    +"。".join(phrases)+"。各案每个控制各自只有一条确定性评价，五法三种子的完整曲线继续按预登记分母记录。",record=cases)
        for p in directory.glob("curve-metrics/*/*.json"):
            d=read(p)
            reward=(f"{d['original_event_return']:.4f}" if d["original_event_return"] is not None else "未观测")
            role=(f"未训练曲线参考 {d['method']} 种子 {d['seed']}" if d["version"]==0 else
                  f"{d['method']} 种子 {d['seed']} 在 {d['version']*256} 个已用事件冻结评价")
            put(tag+"/curve/"+p.stem,p,f"E 的 {role}，{d['case']} 案运行 {d['deterministic_trajectory_s']:.3f} s，终止 {d['terminal_kind']}，实际推进指标 {d['task_progress']:.4f}，原事件回报 {reward}，匹配时间窗内机械功 {d['absolute_mechanical_work_J']:.2f} J。")
    return facts

