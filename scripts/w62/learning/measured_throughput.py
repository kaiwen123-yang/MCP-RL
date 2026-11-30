"""Measure actual E acquisition rate and overlap for the independently sampled first matrix."""
import argparse
from datetime import datetime
from pathlib import Path
import json

import numpy as np
from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import ROOT,RESULT,STUDY


def read(path):
    return json.loads(path.read_text())


def interval_stats(intervals):
    points=sorted((t,kind) for start,end in intervals for t,kind in ((start,1),(end,-1)))
    count=peak=0;prev=points[0][0];occupied={}
    for t,kind in points:
        occupied[count]=occupied.get(count,0.)+(t-prev);count+=kind;prev=t
        peak=max(peak,count)
    span=points[-1][0]-points[0][0]
    return dict(first_unix=points[0][0],last_unix=points[-1][0],elapsed_s=span,peak=peak,
        duration_s_by_concurrent={str(k):v for k,v in sorted(occupied.items()) if v>0},
        mean_concurrent_including_idle=sum(n*s for n,s in occupied.items())/span)


def main(rev):
    snap=ROOT/"work/w62/snapshots"/rev
    raw=snap/"work/w62/learning"/STUDY
    stage=RESULT/"runs"/rev
    matrix=read(stage/"first-real-update-matrix.json")
    index=read(raw/"first-matrix-physical-manifest/manifest.json")["files"]
    pool=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool')
    history=Path('/root/autodl-tmp/MCP-RL-w62/work/w62/pool/samples.jsonl')
    samples=[json.loads(s) for s in history.read_text().splitlines() if s.strip()]
    groups=[];leases=[];trajectory_intervals=[];cpu=0.
    for trial in matrix["trials"]:
        head=trial["method"].lower()+"-s"+str(trial["seed"])
        label=f"w62-e-streams-{head}-v000-{rev}"
        lease=read(pool/"jobs"/(label+".json"))
        started=datetime.fromisoformat(lease["started"]).timestamp()
        finished=lease["slots_released_unix"]
        leases.append((started,finished))
        observed=[s for s in samples if started<=s["wall"]<=finished]
        batch=read(snap/RESULT.relative_to(ROOT)/head/"train-000.json")
        cases={}
        for case,episodes in batch["episodes"].items():
            elapsed=0.;physics=0.;case_cpu=0.;rss=0.
            for ep in episodes:
                prefix=Path(ep["raw"]).relative_to(raw).as_posix()
                begin=index[prefix+"/identity.json"]["mtime_ns"]*1.e-9
                last_live=index[prefix+"/live.json"]["mtime_ns"]*1.e-9
                trajectory_intervals.append((begin,last_live))
                elapsed+=ep["wall_s"];physics+=ep["physical_s"];case_cpu+=ep["cpu_h"]*3600;rss=max(rss,ep["max_rss_gib"])
            cpu+=case_cpu
            cases[case]=dict(simulated_s=physics,collector_wall_s=elapsed,sim_s_per_collector_wall_s=physics/elapsed,
                measured_cpu_seconds=case_cpu,observed_mean_cores=case_cpu/elapsed,max_rss_GiB=rss)
        groups.append(dict(head=head,raw_group_sha256=trial["update_receipt_sha256"],lease_sha256=file_digest(pool/"jobs"/(label+".json")),
            atomic_slot_ids=lease["slots"],registered=lease["registered"],started=lease["started"],released_unix=finished,
            seconds_from_registration_to_lease=started-datetime.fromisoformat(lease["registered"]).timestamp(),
            pool_targets_in_simultaneous_samples=sorted(set(s["width"] for s in observed)),
            actual_occupied_slots_in_samples=sorted(set(len(s["slots"]) for s in observed)),
            pair_sim_s_per_leased_wall_s=trial["physics_s"]/(finished-started),case_streams=cases))
    timing=interval_stats(leases);streams=interval_stats(trajectory_intervals)
    hardware=[s["resources"] for s in samples if timing["first_unix"]<=s["wall"]<=timing["last_unix"]]
    metrics={k:dict(min=float(np.min([h[k] for h in hardware])),median=float(np.median([h[k] for h in hardware])),
                    max=float(np.max([h[k] for h in hardware]))) for k in
        ("total_cpu_cores","available_ram_gib","free_gpu_mib","gpu_util_percent","io_pressure_pct","scratch_free_gib")}
    sim=matrix["totals"]["physics_s"]
    observed_rates=[c["sim_s_per_collector_wall_s"] for g in groups for c in g["case_streams"].values()]
    out=dict(scope="Thirty independent real A/B collectors from the five methods at their first on-policy version. The separate post-QP response rollouts, optimization, native evaluation and rendering are excluded.",
        simulated_total_s=sim,physical_steps=matrix["totals"]["physics_steps"],actual_events=matrix["totals"]["used"],
        E_sim_s_per_end_to_end_wall_s=sim/timing["elapsed_s"],E_closed_events_per_end_to_end_wall_s=matrix["totals"]["used"]/timing["elapsed_s"],
        individual_stream_sim_s_per_collector_wall_s_percentiles=np.percentile(observed_rates,[0,50,100]).tolist(),
        total_measured_collector_cpu_seconds=cpu,mean_E_collector_cores_over_matched_matrix_span=cpu/timing["elapsed_s"],
        lease_overlap=timing,observed_robot_stream_overlap=streams,shared_resource_samples=len(hardware),shared_cgroup_and_GPU=metrics,
        groups=groups,identity="Initial real trajectories were byte-identical across methods within each seed/case. Lease start timestamps have one-second resolution; releases are precise.",
        interpretation="Robot-stream intervals start at the sealed identity before stepping and end at the last 0.5-s live clock. Actual achieved overlap and rate on shared D57 are reported; concurrent tenant load and mixed pool widths limit attribution to a specific hardware width.")
    atomic_json(stage/"first-matrix-resource-measurement.json",out)
    print(round(timing["elapsed_s"],1),round(out["E_sim_s_per_end_to_end_wall_s"],4),round(cpu/timing["elapsed_s"],3),streams["peak"],timing["peak"],len(hardware),
        out["individual_stream_sim_s_per_collector_wall_s_percentiles"],metrics["total_cpu_cores"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("revision")
    main(p.parse_args().revision)

