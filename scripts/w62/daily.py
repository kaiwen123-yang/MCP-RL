"""Maintain the readable day-first section of the single W62 project worklog."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json

SUMMARY_START="<!-- W62 daily readable summaries begin -->"
SUMMARY_END="<!-- W62 daily readable summaries end -->"
EVENTS_START="<!-- W62 Shanghai events begin -->"
EVENTS_TITLE="## W62 实际执行"
W62_INDEX="../results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/index.json"


def pool_days(path,previous):
    if not path.exists():return previous
    days=previous.get("days",{}).copy()
    offset=previous.get("offset",0)
    if path.stat().st_size<offset:days,offset={},0
    with path.open("rb") as f:
        f.seek(offset)
        while True:
            at=f.tell()
            line=f.readline()
            if not line.endswith(b"\n"):
                offset=at;break
            row=json.loads(line);day=row["at"][:10];hw=row["resources"];slots=len(row["slots"])
            d=days.setdefault(day,dict(samples=0,sum_total_cores=0.,peak_slots=0,min_available_ram_GiB=None,
                                      min_free_gpu_MiB=None,max_io_pressure_pct=0.,max_gpu_util_pct=0.))
            d["samples"]+=1;d["sum_total_cores"]+=hw["total_cpu_cores"];d["peak_slots"]=max(d["peak_slots"],slots)
            d["max_io_pressure_pct"]=max(d["max_io_pressure_pct"],hw["io_pressure_pct"])
            d["max_gpu_util_pct"]=max(d["max_gpu_util_pct"],hw["gpu_util_percent"])
            for dst,field in (("min_available_ram_GiB","available_ram_gib"),("min_free_gpu_MiB","free_gpu_mib")):
                d[dst]=hw[field] if d[dst] is None else min(d[dst],hw[field])
    return dict(offset=offset,days=days)


def incremental(delta,actual):
    out=[]
    def z(key):return delta.get(key,0)
    if any(z(k) for k in ("E_requested","E_closed","E_real_used","E_actor_steps","E_critic_updates")):
        out.append(f"E 本次增加 {z('E_requested')} 个请求、{z('E_closed')} 个闭合事件，实际入训 {z('E_real_used')} 条，接受 actor 更新 {z('E_actor_steps')} 次、critic 更新 {z('E_critic_updates')} 次。")
    if any(z(k) for k in ("F_train_pairs","F_train_queries","F_A_updates","F_C_updates","F_final_queries","F_factorial_queries")):
        out.append(f"F 本次新增 {z('F_train_pairs')} 个闭合训练对、{z('F_train_queries')} 条结束的真实训练查询，A/C 非零更新 {z('F_A_updates')}/{z('F_C_updates')} 次，未见与四格查询 {z('F_final_queries')}/{z('F_factorial_queries')} 条。")
    if any(z(k) for k in ("E_original_evaluations_closed","E_legacy_windows_closed","E_reachable_queries_closed","E_curve_episodes_closed","E_control_legacy_windows_closed","E_control_curve_episodes_closed")):
        out.append(f"E 本次结束原资格 {z('E_original_evaluations_closed')} 条、学习头/未训练对照曲线 {z('E_curve_episodes_closed')}/{z('E_control_curve_episodes_closed')} 条、新可达历史查询 {z('E_reachable_queries_closed')} 条，旧机制学习头/未训练对照 {z('E_legacy_windows_closed')}/{z('E_control_legacy_windows_closed')} 条。")
    return out


def selected_facts(day,old,allfacts,changed):
    # Each lane has a fixed evidence preference. Detailed outcomes and per-case data remain in the events and the index.
    prefs={
        "官方学术线路交付":("dedicated/official-delivery",),
        "冻结学习原件预发":("dedicated/early-native-originals",),
        "D57 整轮工期":("dedicated/completion-target",),
        "材料原件压缩与采样":("dedicated/material-archive",),
        "F 冻结视频编码":("dedicated/media/first-encoding",),
        "E 正式曲线视频编码":("dedicated/media/first-E-curve",),
        "训练入槽与入训速度":("dedicated/production-throughput",),
        "物理子步记录":("dedicated/substep-recording",),
        "正式材料观察器":("dedicated/formal-M1-cache",),
        "真实轨迹采集":("dedicated/collectors",),
        "专用计算资源":("dedicated/physics",),
        "GPU 执行响应":("dedicated/E",),
        "GPU 候选求解":("dedicated/CF",),
        "共同控制":("X/original-failure-allocation",),
        "全身控制扰动":("D/load-B-paired","D/load-B-QP","D/matched/","D/matrix"),
        "材料重载":("A1/true-registered-reloads",),
        "材料与价值":("A2/terminal-return-increment","A2/first-effective-action","A2/paired-terminal/v4"),
        "步态与规划":("A_by_C/","B_by_D/","projection/"),
        "策略":("/matched-curve-result/","/post-update-execution","/execution-geometry","/first-matrix","/reachable-controls","/initial-exposure"),
        "原资格与机制对照":("/completed-untrained-legacy/","/original-staged-correction","/paired-legacy-control/","/staged-original/"),
        "联合":("/completed-rounds-by-history","/first-all-heads","F/w62-f16-world-response-v4/"),
    }
    inventory={k:v.copy() for k,v in old.items()}
    for saved in inventory.values():
        for item in saved.values():
            current=allfacts.get(item["id"])
            if current is not None and item["sha256"]==current["sha256"]:
                item["text"]=current["text"];item["path"]=current["path"]
    today=inventory.setdefault(day,{})
    for lane,priority in prefs.items():
        choices=[]
        for name,record in allfacts.items():
            if name not in changed and record.get("measured_day")!=day:continue
            rank=next((i for i,pattern in enumerate(priority) if pattern in name),None)
            if rank is not None:choices.append((rank,name,record))
        if not choices:continue
        rank,name,record=min(choices,key=lambda item:(item[0],item[1]))
        previous=today.get(lane)
        previous_rank=next((i for i,pattern in enumerate(priority) if previous and pattern in previous["id"]),len(priority))
        if previous is None or rank<previous_rank or (rank==previous_rank and name==previous["id"]):
            today[lane]=dict(rank=rank,id=name,text=record["text"],path=record["path"],sha256=record["sha256"])
    return inventory


def video_examples(compact):
    byday={}
    for p in sorted((compact/"motion/observations").glob("*.json")):
        d=json.loads(p.read_bytes());v=d.get("video") or {}
        receipt=compact/"motion/delivery"/(p.stem+".json")
        if not receipt.is_file() or not v.get("frames"):continue
        assets=json.loads(receipt.read_bytes()).get("assets",[])
        a=next((a for a in assets if a["name"].endswith(".mp4") and a.get("verified_unix_s")),None)
        if a is None:continue
        day=datetime.fromtimestamp(a["verified_unix_s"],ZoneInfo("Asia/Shanghai")).date().isoformat()
        stamps=v.get("event_PTS") or []
        item=dict(report=str(p.relative_to(compact)),url=a["url"],frames=v["frames"],fps=v.get("presentation_fps"),
                  end_s=v.get("physics_end_s"),event=stamps[:3] if isinstance(stamps,list) else [],clock="physical")
        if day not in byday or (item["event"] and not byday[day]["event"]):byday[day]=item
    for p in (compact/"learning").glob("*/runs/*/b0-e-development.json"):
        r=json.loads(p.read_bytes())
        for e in r["episodes"]:
            proof=next((p.parent/"delivery").glob("*development-m"+e["id"].split("-m",1)[-1]+".json"),None)
            # Label example: ...-m0-minus. Select a verified MP4 associated with this exact episode path.
            if proof is None:
                candidates=(p.parent/"delivery").glob("*development-m*.json")
                proof=next((f for f in candidates if json.loads(f.read_bytes()).get("roots",{}).get("episode")==e["path"]),None)
            if proof is None:continue
            video=next((v for v in json.loads(proof.read_bytes()).get("assets",[]) if v["name"].endswith(".mp4") and v.get("verified_unix_s")),None)
            if not video:continue
            date=datetime.fromtimestamp(video["verified_unix_s"],ZoneInfo("Asia/Shanghai")).date().isoformat()
            if date in byday:continue
            pts=p.parent/"development-frame-clocks.json"
            if not pts.exists():continue
            rec=json.loads(pts.read_bytes()).get("episodes",{}).get(Path(e["path"]).name)
            if rec:
                byday[date]=dict(report=str(pts.relative_to(compact)),url=video["url"],frames=rec["frames"],fps=rec["fps"],
                           end_s=rec["last_pts_s"],clock="presentation",event=[dict(event="decision",time_s=json.loads(pts.read_bytes())["selected_s"],
                                pts_s=rec["samples"][0]["pts_s"])])
    for p in sorted((compact/"control/attempts").glob("*.json")):
        origin=read_json(p);video=origin.get("video") or {}
        proof=compact/"control/delivery"/p.name
        if not video.get("frames") or not proof.is_file():continue
        a=next((r for r in read_json(proof).get("assets",[]) if r["name"].endswith(".mp4") and r.get("verified_unix_s")),None)
        if a is None:continue
        day=datetime.fromtimestamp(a["verified_unix_s"],ZoneInfo("Asia/Shanghai")).date().isoformat()
        if day not in byday:
            pts=video.get("pts_event_samples",[])
            byday[day]=dict(report=str(p.relative_to(compact)),url=a["url"],frames=video["frames"],fps=30,
                end_s=video["last_pts_s"],clock="presentation",event=pts[:1])
    for p in sorted((compact/"learning").glob("*/runs/*/legacy-video-events/*.json")):
        v=read_json(p);proof=p.parents[1]/"delivery"/("w62-E-"+p.parents[1].name+"-"+v["attempt"]+".json")
        if not proof.is_file() or not v["first_achieved_triple_per_target"]:continue
        asset=next((t for t in read_json(proof)["assets"] if t["name"].endswith(".mp4") and
                    t.get("verified_unix_s") and t.get("digest")=="sha256:"+v["video_sha256"]),None)
        if asset is None:continue
        day=datetime.fromtimestamp(asset["verified_unix_s"],ZoneInfo("Asia/Shanghai")).date().isoformat()
        first=v["first_achieved_triple_per_target"][0]
        event=[dict(event="reload" if phase=="target" else phase,pts_s=d["presentation_s"],time_s=d["material_event_s"])
               for phase,d in first["frames"].items()]
        record=dict(report=str(p.relative_to(compact)),url=asset["url"],frames=v["frames"],fps=v["fps"].split("/")[0],
            end_s=v["last_pts_s"],clock="presentation",event=event,case=v["case"],head=v["head"],interval=v["interval"],entry=v["entry"],
            target=first["target"],world_key=first["world_key"],overlap_mm2=first["exact_overlap_m2"]*1e6,free_s=first["free_interval_s"])
        if day not in byday:byday[day]=record
        elif "legacy" not in byday[day]:byday[day]["legacy"]=record
    return byday


def read_json(p):
    return json.loads(p.read_bytes())


def control_day_milestones(episodes):
    stages={}
    for ident,r in episodes.items():
        if not ident.startswith(("w62-c0-d80f11c159-","w62-reduced-53a65aa07d-")) or r["stage"]!="passed":continue
        p=Path(r["source"])
        ended=r.get("ended_unix")
        if ended is None and p.is_file():
            ended=read_json(p).get("physical_ended_unix_s")
        if ended is None:continue
        day=datetime.fromtimestamp(ended,ZoneInfo("Asia/Shanghai")).date().isoformat()
        role,case,level=ident.split("-")[1],ident.split("-")[-2],ident.split("-")[-1]
        stages.setdefault(day,{}).setdefault(role,{}).setdefault(level,[]).append(case.upper())
    return stages


def section(daily,facts,pool,video,current,now,rel,control_stages):
    total=Counter();blocks=[]
    for day,record in sorted(daily.items()):
        d=Counter(record);total.update(d)
        asof=("（截至"+now.strftime("%H:%M")+"）") if day==now.date().isoformat() else ""
        parts=[f"### {day} 上海日结{asof}",""]
        parts += [f"当天结束控制任务 {d['controller_episodes']} 个、B/C 物理查询 {d['motion_closed']} 个。E 当天请求 {d['E_requested']:,}、闭合 {d['E_closed']:,} 个事件，"
                  f"实际入训 {d['E_real_used']:,} 条，接受 actor 更新 {d['E_actor_steps']:,} 次、critic 更新 {d['E_critic_updates']:,} 次。"
                  f"采集物理时钟日界增量为 {d['E_training_substeps']:,} 步，执行几何另有 {d['E_secant_substeps']:,} 步。",""]
        if day in control_stages:
            labels=[]
            for role,levels in control_stages[day].items():
                reached=", ".join(level.upper()+"（"+"/".join(sorted(cases))+"）" for level,cases in sorted(levels.items(),key=lambda z:int(z[0][1:])))
                labels.append(("完整 C0" if role=="c0" else "消元对照")+"取得 "+reached)
            parts += ["当天按各自冻结身份通过原任务。"+"。".join(labels)+"。",""]
        extra=[]
        if d["A1_registered_model_replays"]:extra.append(f"A1 新完成 {d['A1_registered_model_replays']} 个六法回放与 {d['A1_registered_intervention_replays']} 个同参数历史干预回放")
        if d["A_GPU_updates"]:extra.append(f"A2 完成 {d['A_GPU_updates']} 个 GPU 更新")
        if d["A_paired_validation_substeps"]:extra.append(f"A2 独立机器人验证新增 {d['A_paired_validation_substeps']:,} 个物理步")
        if d["E_development_substeps"]:extra.append(f"E 的三模式开发新增 {d['E_development_substeps']:,} 个物理步")
        if d["E_development_secant_substeps"]:extra.append(f"E 早期方向响应新增 {d['E_development_secant_substeps']:,} 个物理步")
        if d["E_release_margin_development_substeps"]:extra.append(f"E 释放边界复放新增 {d['E_release_margin_development_substeps']:,} 个物理步")
        if extra:parts+=["当天"+"，".join(extra)+"。",""]
        parts += [f"当天 F 开发查询结束 {d['F_development_queries']} 条，正式训练闭合 {d['F_train_pairs']} 对、结束 {d['F_train_queries']} 条真实查询，A/C 非零块更新 {d['F_A_updates']}/{d['F_C_updates']} 次。"
                  f"截至当日，E 累计实际入训 {total['E_real_used']:,}/122,880，达到 8,192 的头为 {total['E_8192']}/15；"
                  f"F 累计训练 {total['F_train_pairs']}/144 对、{total['F_train_queries']}/288 条，未见和单独四格分别 {total['F_final_queries']}/96、{total['F_factorial_queries']}/96。",""]
        for lane,result in facts.get(day,{}).items():
            parts.append(f"- **{lane}**　{result['text']} [实证]({rel}/{result['path']})")
        if facts.get(day):parts+=[""]
        if d["E_real_used"]<d["E_closed"] or (d["E_closed"]>d["E_requested"] and d["E_closed"]):
            parts += ["采集和优化各按本身的真实时间归账。跨日仍打开或等待响应的事件，在闭合或进入优化器的日期分别累计。",""]
        if total["F_final_queries"]<96 or total["F_factorial_queries"]<96:
            parts+=["不同材料上的控制收益与联合训练优势仍待等真实查询预算的冻结比较。未完成的科学预算留在原分母。",""]
        if day in pool:
            r=pool[day]
            parts += [f"共享物理池当日峰值 {r['peak_slots']} 槽。{r['samples']:,} 个资源快照中，共享 cgroup 平均 {r['sum_total_cores']/r['samples']:.2f}/25 核，"
                      f"可回收后 RAM 最低 {r['min_available_ram_GiB']:.2f} GiB，GPU 最低余 {r['min_free_gpu_MiB']:,} MiB，IO pressure 最高 {r['max_io_pressure_pct']:.2f}%。",""]
        if day in video:
            v=video[day]
            events=v.get("event",[])
            if isinstance(events,dict):events=[events]
            marks=[]
            labels={"source":"源足加载","release":"释放","reload":"异足重载","decision":"动作发布"}
            for event in events:
                pts=event.get("pts_s",event.get("video_pts_s"));physical=event.get("time_s",event.get("physical_s"))
                if isinstance(pts,(float,int)):
                    name=labels.get(event.get("event"),event.get("event","采样帧"))
                    note=f"{name} PTS {pts:.3f} s"
                    if isinstance(physical,(float,int)):note+=f"（物理 {physical:.3f} s）"
                    marks.append(note)
            extra="，"+"、".join(marks) if marks else ""
            clock="最后 PTS" if v.get("clock")=="presentation" else "物理时间终点"
            end=f"，{clock} {v['end_s']:.3f} s" if v["end_s"] is not None else ""
            parts += [f"当日验收的视频样例为 {v['frames']} 帧，{v['fps']} fps{end}{extra}。[全程视频]({v['url']}) · [时程依据]({rel}/{v['report']})",""]
            legacy=v.get("legacy")
            if legacy is not None:
                stamps="、".join(f"{e['pts_s']:.3f}" for e in legacy["event"])
                physics="、".join(f"{e['time_s']:.4f}" for e in legacy["event"])
                parts.extend([f"旧十二目标的 {legacy['head']} 在 {legacy['case']}/{legacy['interval']}/{legacy['entry']} 完成全程视频。"
                    f"{legacy['target']} 的地块 {legacy['world_key']}，源足加载、释放与异足再加载的物理时刻依次为 {physics} s，"
                    f"对应 MP4 的呈现时刻为 {stamps} s。离足间隔 {legacy['free_s']:.4f} s，足印重叠 {legacy['overlap_mm2']:.3f} mm²。"
                    f"[全程视频]({legacy['url']}) · [足印、足力与机身姿态]({rel}/{legacy['report']})",""])
        parts += [f"当天纳入 GitHub 核验的资产 {d['github_assets']:,} 项、{d['github_bytes']:,} 字节，累计 {total['github_assets']:,} 项。"
                  f"H 补档当天按实际读回释放 D57 空间 {d['H_new_batch_freed_bytes']:,} 字节，原 W61 独立批次另有 {d['H_W61_prior_freed_bytes']:,} 字节。"
                  f"源码身份、逐项 URL 和摘要见[执行索引]({W62_INDEX})及[原件发布](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/w62-research)。",""]
        blocks.append("\n".join(parts))
    return SUMMARY_START+"\n"+"\n".join(reversed(blocks))+"\n"+SUMMARY_END


def install(text,summary):
    if SUMMARY_START in text:
        a,b=text.index(SUMMARY_START),text.index(SUMMARY_END)+len(SUMMARY_END)
        return text[:a]+summary+text[b:]
    location=text.index(EVENTS_TITLE,text.index(EVENTS_START))+len(EVENTS_TITLE)
    return text[:location]+"\n\n"+summary+"\n"+text[location:]

