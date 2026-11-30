"""Retain the per-physical-episode identities used by the single W62 integrator."""
from collections import Counter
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


def joint_rounds(work,previous):
    clocks=dict(previous.get("F_actual_physical_runs",{}))
    rounds=dict(previous.get("F_closed_rounds",{}))
    runtimes={}
    def clock(job):
        key=str(job.relative_to(work))
        return clocks.setdefault(key,dict(phase=job.name.split("-")[0],support_steps=0,query_steps_by_branch={}))
    for p in sorted(work.glob("w62-f16-world-response-v*/runtime.json")):
        r=read(p);spec=r["config"]
        runtimes[p.parent.name]=dict(sha=r["source"],execution_tree=r["root"],identity=spec["identity"],
               protocol=spec.get("task_protocol"),case=spec.get("case"),primary_history=spec.get("primary_history"),
               entry_gap_by_case=spec.get("entries"),training_case_schedule=spec.get("training_cases"),
               source=str(p),release_condition=spec.get("development_release"),checkpoint_sha256=r.get("checkpoint_sha256"))
    for p in work.glob("w62-f16-world-response-v*/*/*/*/support/support-result.json"):
        clock(p.parents[1])["support_steps"]=read(p)["physical_steps"]
    for p in work.glob("w62-f16-world-response-v*/*/*/*/*/candidate.json"):
        info=read(p);clock(p.parents[1])["query_steps_by_branch"][p.parent.name]=info["query_steps"]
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
            real_query_substeps=sum(q["query_steps"] for q in o["queries"]))
    counters=Counter({"F_support_substeps":0,"F_train_pairs":0,"F_A_updates":0,"F_C_updates":0})
    for stage in ("development","train","final","factorial"):
        counters["F_"+stage+"_queries"]=0
        counters["F_"+stage+"_query_substeps"]=0
    for record in clocks.values():
        phase=record["phase"]
        counters["F_support_substeps"]+=record["support_steps"]
        counters["F_"+phase+"_queries"]+=len(record["query_steps_by_branch"])
        counters["F_"+phase+"_query_substeps"]+=sum(record["query_steps_by_branch"].values())
    for record in rounds.values():
        if record["phase"]=="train":
            counters["F_train_pairs"]+=int(record["queries"]==2)
            counters["F_A_updates"]+=record["updates_A"]
            counters["F_C_updates"]+=record["updates_C"]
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



def component_evidence(compact):
    source=compact/"motion/component-interactions.json"
    if not source.exists():return {}
    grouped=read(source);evidence={}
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
    return evidence
