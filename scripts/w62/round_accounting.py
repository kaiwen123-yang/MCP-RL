"""Retain the per-physical-episode identities used by the single W62 integrator."""
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import json
import hashlib


def read(path):
    return json.loads(path.read_text())


def motion_epochs(compact,source,previous):
    records=dict(previous.get("motion_episodes",{}))
    support=dict(previous.get("motion_support_by_case",{}))
    def observed(key,d,location):
        if "history" not in d:return
        h=d["history"]
        records[key]=dict(case=d["case"],completed=d["completed_query_window"],result=d["reason"],steps=d["query_steps"],
            progress=d["progress_m"],home_error=d["home_error_m"],sources=h["source_opportunities"],pairs=h["released_pairs"],
            matches=h["matches"],first_match=next((p for p in h["pairs"] if p["matched"]),None),source=str(location))
    for p in sorted((compact/"motion/observations").glob("*.json")):
        r=read(p);d=Path(r["originals"])
        rel=(d/"query/result.json").relative_to(source)
        observed(str(rel),r["result"],p)
        if "physical_steps" in r.get("support",{}):
            support[str(d.relative_to(source))]=r["support"]["physical_steps"]
    for p in sorted(source.glob("**/query/result.json")):
        observed(str(p.relative_to(source)),read(p),p)
    for p in source.glob("**/support/support-result.json"):
        support[str(p.parent.parent.relative_to(source))]=read(p)["physical_steps"]
    return records,support


def joint_rounds(work,previous,compact=None):
    clocks=dict(previous.get("F_actual_physical_runs",{}))
    rounds=dict(previous.get("F_closed_rounds",{}))
    runtimes={};protocols={}
    def clock(job):
        key=str(job.relative_to(work))
        return clocks.setdefault(key,dict(phase=job.name.split("-")[0],support_steps=0,query_steps_by_branch={}))
    frozen={}
    if compact is not None:
        summary=compact/"joint/f16-mixed-results.json"
        if summary.exists():
            frozen=read(summary)
            for relative,o in frozen["outcomes"].items():
                job=work/frozen["source_identity"]/relative
                c=clock(job);c["support_steps"]=o["support_steps"]
                for query in o["queries"]:
                    c["query_steps_by_branch"][query["name"]]=query["n_steps"]
                key=str((job/"outcome.json").relative_to(work))
                if key not in rounds:
                    rounds[key]=dict(status=o["status"],arm=o["arm"],seed=o["seed"],phase=o["phase"],idx=o["index"],
                         queries=len(o["queries"]),updates_A=o["A_updates"],updates_C=o["C_updates"],
                         completed_windows=sum(bool(q["completed"]) for q in o["queries"]),
                         successful_queries=sum(bool(q["success"]) for q in o["queries"]),
                         query_matches=sum(q["matches"] for q in o["queries"]),real_query_substeps=sum(q["n_steps"] for q in o["queries"]),
                         material=o["queries"][0]["material"] if o["queries"] else None,source=str(summary))
    for p in sorted(work.glob("w62-f16-world-response-v*/runtime.json")):
        r=read(p);spec=r["config"];protocols[p.parent.name]=r.get("protocol",{})
        runtimes[p.parent.name]=dict(sha=r["source"],execution_tree=r["root"],identity=spec["identity"],
               protocol=spec.get("task_protocol"),case=spec.get("case"),primary_history=spec.get("primary_history"),
               entry_gap_by_case=spec.get("entries"),training_case_schedule=spec.get("training_cases"),
               source=str(p),release_condition=spec.get("development_release"),checkpoint_sha256=r.get("checkpoint_sha256"))
    for p in work.glob("w62-f16-world-response-v*/*/*/*/support/support-result.json"):
        clock(p.parents[1])["support_steps"]=read(p)["physical_steps"]
    for p in work.glob("w62-f16-world-response-v*/*/*/*/*/candidate.json"):
        info=read(p);clock(p.parents[1])["query_steps_by_branch"][p.parent.name]=info["query_steps"]
    for p in work.glob("w62-f16-world-response-v4/*/*/*/*/result.json"):
        job=p.parents[1];branch=p.parent.name
        measured=clock(job).setdefault("registered_history_by_branch",{})
        if branch in measured:continue
        query=read(p);h=query.get("history")
        if not h:continue
        task=protocols[job.parents[2].name]
        lo,hi=task["predeclared_gap_s"][h["gap_class"]];strict=h["gap_class"]=="short"
        pairs=[]
        for pair in h["pairs"]:
            duration=pair["gap_s"]
            side=("below" if duration<lo or strict and duration==lo else
                  "above" if duration>hi or strict and duration==hi else "inside")
            pairs.append(dict(**pair,interval_relation=side,positive_area=pair["overlap_m2"]>0))
        measured[branch]=dict(specimen=query["specimen"],case=query["case"],query_steps=query["query_steps"],
            route_returned=query["route_returned"],success=query["success"],reason=query["reason"],
            source_leg=task["source_leg"],target_leg=task["target_leg"],cell=h["target_key"],condition=h["gap_class"],
            interval_s=[lo,hi],inclusive=not strict,source_opportunities=h["source_opportunities"],
            first_next_RR=h["first_next_RR"],released_pairs=h["released_pairs"],registered_matches=h["matches"],
            actual_pairs=pairs,raw_result=str(p),raw_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    for p in work.glob("w62-f16-world-response-v*/*/*/*/*/live.json"):
        info=read(p)
        if "steps" not in info:continue
        job=p.parents[1];c=clock(job);branch=p.parent.name
        if branch=="support":
            c["support_observed_lower_bound"]=max(c.get("support_observed_lower_bound",0),info["steps"])
        elif c["support_steps"] and branch not in c["query_steps_by_branch"]:
            # The cloned plant clock includes the shared prefix on every branch.
            reads=c.setdefault("observed_query_steps_by_branch",{})
            reads[branch]=max(reads.get(branch,0),0,info["steps"]-c["support_steps"])
    for p in sorted(work.glob("w62-f16-world-response-v*/*/*/*/outcome.json")):
        o=read(p);measure=clock(p.parent)
        if "support_steps" in o:measure["support_steps"]=o["support_steps"]
        for name,q in zip(o.get("query_names",[]),o["queries"]):
            measure["query_steps_by_branch"][name]=q["query_steps"]
        rounds[str(p.relative_to(work))]=dict(status=o["status"],arm=o["arm"],seed=o["seed"],phase=o["phase"],idx=o["index"],
            queries=len(o["queries"]),updates_A=o["updates_A"],updates_C=o["updates_C"],specimen=o.get("specimen"),
            completed_windows=sum(bool(q.get("completed")) for q in o["queries"]),
            successful_queries=sum(bool(q.get("success")) for q in o["queries"]),
            query_matches=sum(q.get("matches",0) for q in o["queries"]),
            real_query_substeps=sum(q["query_steps"] for q in o["queries"]),
            support_digest=o.get("physical_support_digest"),optimizer_losses=o.get("objective"),
            measured_branches={name:{k:q.get(k) for k in ("physical_cost","calibration_cost","joint_cost","completed","success","reason","query_steps",
                   "source_opportunities","matches","case","gap_regime","route_returned","active_C_decisions","physical_progress_m")}
                for name,q in zip(o.get("query_names",[]),o["queries"])})
    counters=Counter({"F_support_substeps":0,"F_train_pairs":0,"F_A_updates":0,"F_C_updates":0})
    for stage in ("development","train","final","factorial"):
        counters["F_"+stage+"_queries"]=0
        counters["F_"+stage+"_query_substeps"]=0
        counters["F_"+stage+"_observed_queries"]=0
        counters["F_"+stage+"_query_substeps_observed_lower_bound"]=0
    for record in clocks.values():
        phase=record["phase"]
        counters["F_support_substeps"]+=record["support_steps"]
        counters["F_"+phase+"_queries"]+=len(record["query_steps_by_branch"])
        counters["F_"+phase+"_query_substeps"]+=sum(record["query_steps_by_branch"].values()) 
        combined={**record.get("observed_query_steps_by_branch",{}),**record["query_steps_by_branch"]}
        counters["F_support_substeps_observed_lower_bound"]+=max(record["support_steps"],record.get("support_observed_lower_bound",0))
        counters["F_"+phase+"_observed_queries"]+=len(combined)
        counters["F_"+phase+"_query_substeps_observed_lower_bound"]+=sum(combined.values())
    for record in rounds.values():
        if record["phase"]=="train":
            counters["F_train_pairs"]+=int(record["queries"]==2)
            counters["F_A_updates"]+=record["updates_A"]
            counters["F_C_updates"]+=record["updates_C"]
    if frozen:
        identity=frozen["source_identity"]
        for key,r in frozen["outcomes"].items():
            ref=identity+"/"+key+"/outcome.json"
            if ref in rounds and "pair_cost_attribution" in r:
                rounds[ref]["pair_cost_attribution"]=r["pair_cost_attribution"]
        if identity in runtimes and "update_attribution_all_train" in frozen["groups"]:
            runtimes[identity]["actual_update_attribution"]=frozen["groups"]["update_attribution_all_train"]
    return rounds,clocks,runtimes,counters


def short_model_summary(record):
    if record.get("heldout_status")!="completed":return ""
    rows=[]
    for h in ("20","100","350"):
        m=record["metrics"][h]
        signs=[r["direction_agrees"] for r in record["paired_first_decisions"] if r["horizon_ms"]==int(h)]
        rows.append(f"{h} ms 的足力分量 RMSE 为 {m['per_force_coordinate_rmse_N']:.2f} N，实测短成本差方向相符 {sum(signs)}/{len(signs)}")
    return (f"A2 的独立 B 案评价共使用 {record['evaluation_real_steps']} 个物理步。"+"。".join(rows)+
            "。以上比较同一起点的两个有限扰动候选。自然终端价值和长时梯度仍无使用资格。")



def component_evidence(compact,physical_observations=None):
    source=compact/"motion/component-interactions.json"
    if not source.exists():return {}
    from w62.dedicated_evidence import evidence as dedicated_evidence
    grouped=read(source);evidence=dedicated_evidence(compact)
    def keep(key,record,text):
        encoded=json.dumps(record,sort_keys=True,ensure_ascii=False).encode()
        evidence[key]=dict(sha256=hashlib.sha256(encoded).hexdigest(),path=str(source.relative_to(compact)),text=text)
    for key,r in grouped.get("initial_projection",{}).items():
        if r.get("status")!="measured_same_initial_publication":continue
        arm="足内私有历史" if "-footlocal-" in key else "历史重置" if "-reset-" in key else None
        if arm is None:continue
        case=key.split("/")[0].upper()
        keep("projection/"+key,r,
            f"C 的 {case} 案在 {r['time_s']:.3f} s 比较共享历史与{arm}的同状态首个候选。模式选择为 {r['winner']}。意图力差 {r['force_intent_difference_norm']:.5f} N，"
            f"MPC 力差 {r['force_MPC_difference_norm']:.5f} N，受约束分配与 WBC 力差分别为 {r['force_redistributed_difference_norm']:.5f} 和 {r['force_WBC_difference_norm']:.5f} N。"
            f"100 ms 后实测力差 {r['measured_force_difference_after_100ms_N']:.6f} N。该比较的曝光范围为首个决策。")
    for family in ("A_by_C","B_by_D"):
        for case,r in grouped.get(family,{}).items():
            if r.get("status")!="four_complete_windows":continue
            d=r["cellwise_11_minus_10_minus_01_plus_00"]
            methods="A × C" if family=="A_by_C" else "B × D"
            q=sum(outcome=="task_complete" for outcome in r["task_outcomes"])
            keep(family+"/"+case,r,f"{methods} 在 {case.upper()} 案已有四个完整配对窗口，{q}/4 达成预登记任务。按 11−10−01+00 计算，机械功交互项为 {d['absolute_work_J']:+.2f} J，推进量交互项 {d['progress_m']:+.4f} m，滑移量交互项 {d['slip_m']:+.4f} m。")
    source=compact/"joint/f16-mixed-results.json"
    if source.is_file():
        data=read(source)
        for name,round_result in sorted(data.get("outcomes",{}).items()):
            if round_result.get("phase")!="development":continue
            variants={r["name"]:r for r in round_result.get("queries",[])}
            if "fixed_B0" not in variants or "fixed_AC" not in variants:continue
            fixed,learned=variants["fixed_B0"],variants["fixed_AC"]
            same=fixed["prefix_sha256"]==learned["prefix_sha256"]
            label="均从同一个真实支撑状态出发" if same else "的支撑起点摘要不同"
            keep("F/"+data["source_identity"]+"/"+name,round_result,
                f"F 混合任务的开发材料 {fixed['material']}、{fixed['case']} 案 {fixed['regime']} 条件下，固定 B0 与固定 A+C {label}。"
                f"两支真实查询分别运行 {fixed['n_steps']}/{learned['n_steps']} 步，指定 source 机会 {fixed['opportunities']}/{learned['opportunities']}，"
                f"释放后异足对 {fixed['pairs']}/{learned['pairs']}，预登记间隔匹配 {fixed['matches']}/{learned['matches']}。"
                f"A+C 在真实查询中执行 {learned['active_plans']} 次已激活决策。两支的整窗机械功分别为 {fixed['work_J']:.2f}/{learned['work_J']:.2f} J，同一协议成本为 {fixed['cost']:.4f}/{learned['cost']:.4f}。")
        initial=[row for row in data.get("outcomes",{}).values() if row.get("phase")=="train" and row.get("index")==0]
        if len(initial)==12 and all(len(r["queries"])==2 for r in initial):
            branches=[q for pair in initial for q in pair["queries"]]
            specimens=sorted({q["material"] for q in branches})
            conditions="、".join(sorted({q["case"]+"/"+q["regime"] for q in branches}))
            material_names="、".join(map(str,specimens))
            accepted_A=sum(r["A_updates"] for r in initial);accepted_C=sum(r["C_updates"] for r in initial)
            joint=sum(bool(r["A_updates"] and r["C_updates"]) for r in initial if r["arm"]=="simultaneous")
            success=sum(q["success"] for q in branches)
            keep("F/"+data["source_identity"]+"/first-all-heads",
                 dict(specimens=specimens,initial_heads=[(r["arm"],r["seed"],r["support_digest"]) for r in initial],accepted=[accepted_A,accepted_C],success=success),
                 f"F 四法三种子的首轮各自完成，共 {len(initial)} 对、{len(branches)} 条真实 16 s 查询，查询物理 {sum(q['n_steps'] for q in branches)} 步。"
                 f"本轮使用训练材料 {material_names}，入射与间隔为 {conditions}，完整任务达成 {success}/{len(branches)}。A、C 实际非零块更新分别为 {accepted_A}/{accepted_C} 次，"
                 f"simultaneous 的三个头中 {joint} 个在同一轮同时更新两块。这是新身份上的联合执行证据，等预算完整训练、未见与独立四格评价分别计量。")
        complete_rounds={int(i):g for i,g in data.get("groups",{}).get("training_rounds",{}).items()
                         if g.get("closed_signed_pairs")==12 and g.get("true_queries")==24}
        if len(complete_rounds)>=2:
            strata={};durations={}
            for key,result in data["outcomes"].items():
                if result["phase"]!="train" or result["index"] not in complete_rounds:continue
                physical=(physical_observations or {}).get(data["source_identity"]+"/"+key,{}).get("registered_history_by_branch",{})
                for q in result["queries"]:
                    label=f"{q['material']}/{q['case']}/{q['regime']}"
                    g=strata.setdefault(label,Counter())
                    g.update(windows=1,success=int(bool(q["success"])),pairs=q["pairs"],matches=q["matches"],
                             zero_mature_C=int(q.get("active_plans")==0))
                    observed=physical.get(q["name"])
                    if observed is None:continue
                    g.update(known=1,no_pair=int(observed["released_pairs"]==0))
                    for pair in observed["actual_pairs"]:
                        g.update(outside_short=int(pair["interval_relation"]=="below"),outside_long=int(pair["interval_relation"]=="above"),
                                 zero_overlap=int(not pair["positive_area"]))
                        durations.setdefault(label,[]).append(pair["gap_s"])
            lines=[]
            for label,g in sorted(strata.items()):
                text=(f"{label} 达成 {g['success']}/{g['windows']}，异足对 {g['pairs']} 个，间隔匹配 {g['matches']} 个，"
                      f"{g['zero_mature_C']} 条无成熟 C 决策")
                if g["known"]==g["windows"]:
                    span=durations.get(label,[])
                    text+=(f"。有 {g['no_pair']} 条未形成配对，{g['outside_short']} 对过短、{g['outside_long']} 对过长，{g['zero_overlap']} 对面积为零")
                    if span:
                        text+=(f"，实测离足间隔均为 {span[0]:.4f} s" if min(span)==max(span) else
                               f"，实测离足间隔 {min(span):.4f} 至 {max(span):.4f} s")
                lines.append(text)
            frozen=[r["update_attribution"] for r in complete_rounds.values()]
            total=sum(r["nonzero_updates"] for r in frozen);cal_only=sum(r["nonzero_update_only_calibration_differs_in_joint_cost"] for r in frozen)
            keep("F/"+data["source_identity"]+"/completed-rounds-by-history",
                 dict(rounds=sorted(complete_rounds),strata=strata,durations=durations,nonzero_updates=total,calibration_only=cal_only),
                 f"F 已有 {len(complete_rounds)} 轮全部 12 个头完成同一训练条件的正负查询。"+"。".join(lines)+
                 f"。{total} 个非零外层更新中，有 {cal_only} 个配对的物理成本相等，联合成本差仅来自校准项。每对内部复用同一真实支撑前序。")
            closed=max(r["lease_end"] for r in data["outcomes"].values() if r["phase"]=="train" and r["index"] in complete_rounds)
            if physical_observations:
                evidence["F/"+data["source_identity"]+"/completed-rounds-by-history"]["path"]="index.json"
            evidence["F/"+data["source_identity"]+"/completed-rounds-by-history"]["measured_day"]=datetime.fromtimestamp(closed,ZoneInfo("Asia/Shanghai")).date().isoformat()
        for name,r in sorted(data["outcomes"].items()):
            if r["phase"]!="train" or len(r["queries"])!=2:continue
            detail=r.get("pair_cost_attribution",{})
            if not (all(q.get("regime")=="recovered" and q.get("active_plans")==0 for q in r["queries"])
                    and detail.get("plus_minus_physical_cost")==0 and detail.get("plus_minus_joint_cost",0)!=0):continue
            q0,q1=r["queries"]
            keep("F/"+data["source_identity"]+"/calibration-only-unexposed",dict(name=name,cost=detail,physical=q0["physical_cost"]),
                f"材料 {q0['material']} 的 {q0['case']} 案 {q0['regime']}，{r['arm']} 种子 {r['seed']} 第 {r['index']} 项两支均走完真实查询，成熟后 C 决策为 0/0。"
                f"两支物理成本均为 {q0['physical_cost']:.8f}，含校准项的联合成本正减负为 {detail['plus_minus_joint_cost']:.8f}。"
                f"该阶段优化器实际采用 {detail['optimizer_objective']}，正负差 {detail['plus_minus_optimizer_loss']:.8f}，A/C 非零更新 {r['A_updates']}/{r['C_updates']}。")
            break
        for key,head_result in sorted(data.get("groups",{}).get("by_head",{}).items()):
            if not key.startswith("train/") or head_result.get("signed_pairs",0)!=12:continue
            keep("F/"+data["source_identity"]+"/"+key,head_result,
                 f"F 的 {key} 已完成 12 个匹配训练对、{head_result['real_queries']} 个当前候选真实查询。完成整窗 {head_result['full_window']} 个，"
                 f"达成完整任务 {head_result['tasks_met']} 个。冻结后的独立实例与组件交换单列。")
    source=compact/"material/registered-revisit.json"
    if source.is_file():
        a1=read(source);c=a1["coverage"];by=a1["material_balanced_estimates"]["all"]
        shared=by["world_response"]["equal_material_then_equal_window"]
        private=by["world_response-private"]["equal_material_then_equal_window"]
        embedding=by["embedding"]["equal_material_then_equal_window"]
        local=a1["per_registered_reload"]
        improved=sum(r["methods"]["world_response"]["error_given_measured_boundary_N"]<
                     r["methods"]["world_response-private"]["error_given_measured_boundary_N"] for r in local)
        delayed=a1["prospective_last_measured_Fz_baseline"]["equal_material_RMSE_N"]
        reload_mae={name:a1["reload_force_and_residual_summary"][name]["equal_material_MAE"]["exact_force_abs_error_N"]
                    for name in ("frozen_PANN","spectrum_nnls","world_response")}
        keep("A1/true-registered-reloads",dict(coverage=c,material=shared,private=private,embedding=embedding,
            last_force=delayed,reload_mae=reload_mae,reloads=[(r["material"],r["RR_id"]) for r in local],lower=improved),
            f"A1 的六种冻结模型在 {c['distinct_materials']} 种材料、{c['physical_windows']} 条真实固定 B0 查询上完成 {c['six_method_replays']} 次匹配回放。"
            f"{c['positive_FR_RR_pairs']} 次正重叠跨足重载分属 {len(set(r['material'] for r in local))} 种材料，其中 {c['matched_targets']} 次满足指定间隔。"
            f"给定已观测的足底边界，{improved}/{len(local)} 次 RR 加载瞬间的全足载荷估计均以共享历史优于逐足私有。"
            f"在有重载的材料内等权比较，冻结 PANN、谱 NNLS 和世界共享的瞬时载荷 MAE 为 "
            f"{reload_mae['frozen_PANN']:.2f}、{reload_mae['spectrum_nnls']:.2f}、{reload_mae['world_response']:.2f} N。"
            f"按材料等权汇总整窗承载力，世界共享、逐足私有和 embedding 的 RMSE 分别为 {shared['conditioned_bearing_force_RMSE_N']:.3f}、{private['conditioned_bearing_force_RMSE_N']:.3f}、{embedding['conditioned_bearing_force_RMSE_N']:.3f} N。"
            f"只使用上一次足端状态与速度预测后续 8 ms 时，世界共享的 RMSE 为 {shared['prospective_eight_ms_bearing_RMSE_N']:.3f} N，直接沿用上次测力为 {delayed:.3f} N。"
            f"复用了 {c['original_0_2ms_support_steps']+c['original_0_2ms_query_steps']:,} 个旧仿真子步，新增物理 {c['new_physical_steps']} 步。")
    source=compact/"material/registered-reload-basis.json"
    if source.is_file():
        basis=read(source);cov=basis["equally_weighted_four_material_coverage_with_the_same_error_radius"]
        physical=read(compact/"material/registered-revisit.json")
        common=physical["material_balanced_estimates"]["all"]["world_response"]["equal_material_then_equal_window"]
        foot=basis["physical_model_geometry"]["A"]["feet"]["FR"]["sphere_radius_m"]
        pad=physical["per_registered_reload"][0]["half_width_m"]
        keep("A1/registered-common-error-radius",dict(foot=foot,pad=pad,means=cov,headroom=common["normal_force_cap_mean_headroom_N"]),
             f"A1 逐重载比较采用已加载的机器人球足半径 {1000*foot:.0f} mm，材料面积积分的等效方足半宽为 {1000*pad:.3f} mm。"
             f"在每窗共用的支持校准误差半宽下，四材料平均覆盖率为世界共享 {cov['world_response']:.3f}、逐足私有 {cov['world_response-private']:.3f}、"
             f"重置历史 {cov['world_response-reset']:.3f}。同一 1 mm 压入域上界覆盖全部承载记录，世界共享平均余量为 {common['normal_force_cap_mean_headroom_N']:.1f} N。")
    source=compact/"material/value-role.json"
    if source.is_file():
        v=read(source);study=v["shuttle"];scores=study["scores"]
        baseline=scores["causal_state_action"]["all"]
        augmented=scores["causal_plus_frozen_A2"]["all"]
        random=scores["causal_plus_random_response"]["all"]
        roi=dict(protocol=v["protocol_sha256"],source=study["source_manifest_sha256"],readout=v["frozen_readout_sha256"],
                 baseline=baseline,augmented=augmented,random=random,train=study["folds"]["train"],test=study["folds"]["test"])
        keep("A2/terminal-return-increment",roi,
             f"A2 终端读出的 {study['landmark_observed']}/{study['landmark_requested']} 个预登记时刻均有实测输入。按完整物理轨迹去重，训练 {study['folds']['train']['distinct_physical_episodes']} 条，"
             f"独立材料与入射验证 {study['heldout_unique_physical_episodes']} 条。同一因果状态和已知动作基线的 F 终端回报 RMSE 为 {baseline['terminal_return']['RMSE']:.4f}，"
             f"加入冻结 A2 短响应后为 {augmented['terminal_return']['RMSE']:.4f}，加入匹配随机响应为 {random['terminal_return']['RMSE']:.4f}。"
             f"任务达成 Brier 分数由 {baseline['success_Brier']:.5f} 至 {augmented['success_Brier']:.5f}，本次独立评价未显示 A2 终端增量。")
        native=v["original_E"];score=native["score_on_B60"]
        measured=score["recorded_matched_zero_actor_or_fixed_critic"]["RMSE"]
        causal=score["causal_observation_readout"]["RMSE"]
        keep("E/observed-terminal-return",dict(model=v["frozen_readout_sha256"],scores=score,source=native["transferred_critic_identity"]),
             f"E 原路线四条 E60 在真实到家终止处结算，四条 E30 在窗口末截断。用 A 案 {native['E60_fit_A_event_rows']} 个事件拟合读出，"
             f"B 案两条真实完整策略轨迹有 {native['E60_test_B_event_rows']} 个嵌套事件。匹配的未训练价值输出 RMSE 为 {measured:.5f}，因果观测读出为 {causal:.5f}。"
             f"自然物理失败终点有 {native['observed_true_physical_failure_terminals']} 个，失败风险的区分仍无此处证据。")
    for version in ("v3","v4"):
        source=compact/f"material/value-role-fork-{version}.json"
        if not source.exists():continue
        v=read(source)
        stages=v["by_landmark_equal_start_calibration"]
        data={k:{name:stages[k][name]["return_calibration"]["RMSE"] for name in ("causal_state_action","causal_plus_frozen_A2")}
              for k in ("common_prebranch","first_issued")}
        first=data["common_prebranch"];issued=data["first_issued"]
        keep("A2/paired-terminal/"+version,dict(model=v["frozen_readout_sha256"],pairs=v["evaluated_common_starts"],scores=data),
             f"在 F {version} 的 {v['evaluated_common_starts']} 个共同支撑起点、{v['real_queries_with_scores']} 个真实未来分支上，"
             f"整窗回报在分支前的 RMSE 为因果基线 {first['causal_state_action']:.4f}、加入 A2 后 {first['causal_plus_frozen_A2']:.4f}。"
             f"首次发布动作时分别为 {issued['causal_state_action']:.4f}/{issued['causal_plus_frozen_A2']:.4f}。这次复用了 {v['reused_query_steps']} 个实际查询子步，新增真实物理 {v['new_physical_steps']} 步。")
    source=compact/"material/value-role-effective-action.json"
    if source.exists():
        v=read(source);later=[r for r in v["comparisons"] if r["version"]=="v4"]
        changed=[r for r in later if r["localization"]=="different_issued_action"]
        identical=[r for r in later if r["localization"]=="identical_entire_issued_sequence"]
        if changed:
            times="、".join(f"{r['effective_actions'][0]['t']:.3f}" for r in changed)
            differences="、".join(f"{r['realized_second_minus_first']:.4f}" for r in changed)
            keep("A2/first-effective-action",dict(kernel=v["kernel_sha256"],outcomes=v["localization_counts"],times=times),
                 f"F v4 的短间隔两对在前五次发布中取得相同命令，首次实际分岔时刻为 {times} s，两条整窗回报差为 {differences}。"
                 f"恢复间隔的 {len(identical)} 对在整个查询的命令序列相同。首条动作相同的窗口仅提供条件回报校准，局部梯度结论需相应动力学证据。")
    source=compact/"control/replay-wrench.json"
    inverse=compact/"control/replay-inverse"
    if source.exists() and inverse.is_dir():
        rows=read(source);large=[r for r in rows if r["target_N"]>1000]
        references={r["run"]:r for r in (read(p) for p in inverse.glob("*.json"))}
        if len(large)==4 and all(r["run"] in references for r in large):
            upper=[references[r["run"]]["upper_N"] for r in large]
            gain=[r["row_gain_norm_normalized"] for r in large]
            unavailable=sum(not r["required_wrench_saved_at_failed_tick"] for r in large)
            keep("X/original-failure-allocation",dict(target=[r["target_N"] for r in large],upper=upper,gain=gain),
                 f"已在原 5 kHz 足力和保存姿态上复放四次材料目标越界。实测法向力为 {min(r['measured_N'] for r in large):.2f} 至 {max(r['measured_N'] for r in large):.2f} N，"
                 f"四次重建的承载上界为 {min(upper):.2f} 至 {max(upper):.2f} N，原请求为 {min(r['target_N'] for r in large):.2f} 至 {max(r['target_N'] for r in large):.2f} N。"
                 f"重建加权矩阵的归一化逆映射法向行增益为 {min(gain):.1f} 至 {max(gain):.1f}。其中 {unavailable} 个故障时刻缺少当周期请求 wrench，前一保存请求的反事实复算保留其时间来源。")
    source=compact/"operations/admission-cpu-reuse-measured.json"
    if source.exists():
        v=read(source);actual=v["groups"]
        shared=actual["shared_measured_window"];fresh=actual["new_measurement"]
        keep("pool/shared-cpu-sampling",actual,
             f"W62 动态池对同一锁占用下的并发申请共享一个实测 CPU 窗。现场 {shared['sampled_job_receipts']} 份复用读数的感知用时中位数为 {shared['sensor_query_median_s']:.3f} s，"
             f"{fresh['sampled_job_receipts']} 份重新测量为 {fresh['sensor_query_median_s']:.3f} s，复用读数最大年龄为 {shared['max_reading_age_s']:.3f} s。"
             "每次申请仍检查 RAM、显存、IO、磁盘及原子租约。本项测量覆盖准入感知过程。")
    source=compact/"operations/admission-cpu-followup.json"
    if source.is_file():
        v=read(source);b=v["before"];a=v["after"]
        keep("pool/observed-followup",v,
             f"同为 16 槽物理池，准入调整前、后两个约一小时窗口的实际采样间隔中位数分别为 {b['actual_sample_interval_p50_p95_s'][0]:.2f}/{a['actual_sample_interval_p50_p95_s'][0]:.2f} s，"
             f"时间加权占用 {b['mean_occupied_physical_slots']:.2f}/{a['mean_occupied_physical_slots']:.2f} 槽，"
             f"有资源合格的等待票据时，未占用的槽时为 {b['unused_slot_hours_with_resource_eligible_waiters']:.3f}/{a['unused_slot_hours_with_resource_eligible_waiters']:.3f} 槽·小时。"
             f"两窗口等待数中位数 {b['waiting_tickets_median']:.0f}/{a['waiting_tickets_median']:.0f}，整机负载与任务组合同时变化。单个剩余槽仍须等待双采集的第二槽。")
    source=compact/"operations/native-e600-claims-first-admission.json"
    if source.is_file():
        receipt=read(source);q=receipt["research_result"];e=receipt["oldest_preserved_E_dual"]
        keep("pool/sealed-native-disk-first-admission",dict(ticket=receipt["ticket_sha256"],research=q["sha256"],accepted=e["atomic_slots"]),
             f"真实 D 延迟/偏置 A 案的共同基线申请 {receipt['requested_scratch_GiB']:.1f} GiB，当时总 CPU 为 {receipt['aggregate_CPU_cores']:.2f}/25 核。"
             f"八条 E600 的已封同盘独占物理分片为 {receipt['actual_closed_same_device_credit_GiB']:.2f} GiB，扣除真实占用承诺及其他项目保留，"
             f"旧口径可用 {receipt['old_remaining_GiB']:.2f} GiB，校正后 {receipt['corrected_remaining_GiB']:.2f} GiB。"
             f"D 在槽 {receipt['launching_slot_ids'][0]} 真实执行 {q['physical_substeps']:,} 子步，WBC 求解器在 {q['simulation_s']:.3f} s 报告 primal infeasible，此次运行停止。"
             f"原 E-Fisher/6202 的等候票据亦按原规则同时取得 {e['atomic_slots']} 两槽，两个采集器的独立物理时钟均有记录。")
    return evidence


def active_telemetry(jobs,work,pool,lease_root):
    """Join PIDs and flushed physical clocks to the actual kernel lease, including both E collectors."""
    live=[]
    for job in jobs:
        if job['state'] not in ('running','waiting'):continue
        row={key:job.get(key) for key in ('job','state','owner_pid','pid','runtime','command','executed_command','slots','slots_requested','registered','started','demand')}
        live.append(row)
        if job['state']!='running':continue
        name=job['job'];args=job['command'];runtime=Path(job['runtime'])
        paths=[]
        if name in pool['clocks']:paths.append(('native',Path(pool['clocks'][name]['path'])))
        if len(args)>=3 and args[2] in ('collect','measure') and Path(args[1]).name=='split_budget.py':
            method,seed,version=args[-3:];base=runtime/'work/w62/learning/w62-e-b0-execution-v1'/(method.lower()+'-s'+seed)
            if args[2]=='collect':
                for case in ('A','B'):
                    paths.extend((case+'/'+p.parent.name,p) for p in (base/f'train-{int(version):03d}-{case}').glob('*/live.json'))
            else:
                paths.extend((p.parent.name,p) for p in (base/f'geometry-{int(version):03d}').glob('*/live.json'))
        elif len(args)>=3 and args[1:3]==['-m','w62.learning.final']:
            stem=name.removesuffix('-'+runtime.name);d=runtime/'work/w62/learning/w62-e-b0-execution-v1/final-originals'/stem
            paths.append(('native R12',d/'live.json'))
        elif name.startswith('w62-f16-v4-') and 'w62.joint.campaign' in args:
            phase,arm,seed,index=args[-4:]
            d=work/'w62-f16-world-response-v4'/arm/seed/(phase+'-'+f'{int(index):02d}')
            paths.extend((p.parent.name,p) for p in d.glob('*/live.json'))
        elif '--out' in args:
            d=Path(args[args.index('--out')+1])
            paths.extend((p.parent.name,p) for p in [d/'live.json',*d.glob('*/live.json')])
        readouts={}
        for label,p in paths:
            if not p.is_file():continue
            q=read(p);t=q.get('physical_s',q.get('physical_time_s'))
            if t is None:continue
            readouts[label]=dict(pid=q.get('pid'),physical_clock_s=t,reported_native_steps=q.get('steps'),
                stage_closed=(p.parent/'result.json').is_file() or (p.parent/'support-result.json').is_file(),
                last_flush_unix_s=p.stat().st_mtime,path=str(p))
        row['flushed_physical_clocks']=readouts
    queued=[j for j in jobs if j['state']=='waiting' and j.get('resource_sample',{}).get('scratch_claims_gib') is not None]
    admission={}
    if queued:
        last=max(queued,key=lambda j:j['sampled']);s=last['resource_sample'];floor=read(lease_root/'capacity.json')['spare_scratch_gib']
        admission=dict(at=last['sampled'],ticket=last['job'],target=s['physical_slot_target'],occupied=s['physical_slots_occupied'],
            free_slots=s['assignable_physical_slots'],actually_free_scratch_GiB=s['scratch_free_gib'],existing_scratch_claims_GiB=s['scratch_claims_gib'],
            gross_slot_commitment_GiB=s.get('scratch_gross_slot_commitments_gib',s['scratch_claims_gib']),
            applied_verified_sealed_output_credit_GiB=s.get('verified_written_native_credit_gib',0.),
            other_project_disk_floor_GiB=floor,remaining_scratch_after_claims_and_floor_GiB=s['scratch_free_gib']-s['scratch_claims_gib']-floor,
            measured_total_cpu_cores=s['total_cpu_cores'],available_RAM_GiB=s['available_ram_gib'],free_GPU_MiB=s['free_gpu_mib'],
            io_pressure_pct=s['io_pressure_pct'],demand=last['demand'],
            note='This resource sample is taken under the kernel admission lock. The governor gross ready count is before existing scratch claims. Only new admission processes can deduct evidenced closed same-device chunks, with a whole-run reference floor. Flushed F branch clocks include the shared support; per-query and per-support steps are in F_actual_physical_runs.')
    return live,admission
