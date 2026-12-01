"""Persistent, independent W62 response fitting, native counterfactual scoring and exact-batch optimizer replay."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

from w62.learning.gpu_response.data import load_set,fold_data
from w62.learning.gpu_response.kernel import Models,planned_bytes,sync
from w62.learning.gpu_response.optimize import evaluate
from w62.learning.gpu_response.paths import CONFIG,DEST,LEDGER,ROOT,STORE,digest,read,write
from w62.learning.gpu_response.score import counterfactuals,ordinary

GIB=1024**3
SEEDS=(6201,6202,6203)
SPEC=read(CONFIG)


def caps():
    return {m+"-s"+str(s):sum(read(p)["status"]=="updated" for p in (LEDGER/(m+"-s"+str(s))).glob("train-*.json"))
            for m in SPEC["methods"] for s in SEEDS}


def clock():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def freeze_schedule():
    p=STORE/"initial-schedule.json"
    if p.is_file():return read(p)
    actual=caps()
    record=dict(at=clock(),ordinary_closed_versions=actual,actual_registered_2048_prefix={h:min(8,v) for h,v in actual.items()},
        training_and_physical_increment=0,protocol_sha256=digest(CONFIG),source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    write(p,record);write(DEST/"registration.json",record)
    return record


def run_fold(d,fold,device,where,save_model=True,retain_predictions=False):
    where.mkdir(parents=True,exist_ok=True)
    stream=torch.cuda.Stream() if device=="cuda" else None
    with (torch.cuda.stream(stream) if stream else nullcontext()):
        sync(device);start=time.perf_counter();cpu0=time.process_time()
        model=Models(fold,device);sync(device);fit_wall=time.perf_counter()-start
        mark=time.perf_counter()
        scores,full=ordinary(d,fold,model)
        external,embedded=counterfactuals(d,fold,model);sync(device)
        train_score=time.perf_counter()-start
        arrays=model.save_arrays(fold) if save_model else None
        result=dict(fold=fold["info"],device=device,fit_wall_s=fit_wall,predict_score_wall_s=time.perf_counter()-mark,
                    end_to_end_fit_and_real_scores_wall_s=train_score,process_cpu_s=time.process_time()-cpu0,
                    relative_regularized_solve_residual=model.relative_residual,actual_two_kernel_bytes=model.bytes_training_kernels,model_rows=model.rows,
                    ordinary=scores,paired=external,peak_process_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    if save_model:np.savez_compressed(where/"response-kernels.npz",**arrays)
    if retain_predictions:np.save(where/"ordinary-reference.npy",full)
    write(where/"predicted-operators.json",embedded);write(where/"scores.json",result)
    return result


def cpu_reference(phase):
    torch.set_num_threads(2)
    root=STORE/"stages"/phase;cfg=read(root/"dataset.json")
    start=time.perf_counter();d,anchors,_=load_set(cfg["caps"]);f=fold_data(d,anchors,SEEDS[0]);ready=time.perf_counter()
    rec=run_fold(d,f,"cpu",root/"cpu-6201",False,True)
    write(root/"cpu-resource.json",dict(source_train_sha256=f["info"]["training_key_sha256"],load_and_prepare_s=ready-start,
        total_wall_s=time.perf_counter()-start,fit_and_score_wall_s=rec["end_to_end_fit_and_real_scores_wall_s"],
        threads=torch.get_num_threads(),peak_RSS_B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


def compare_cpu(root):
    cpu=read(root/"cpu-6201/scores.json");gpu=read(root/"gpu-6201/scores.json")
    a=np.load(root/"cpu-6201/ordinary-reference.npy",mmap_mode="r");b=np.load(root/"gpu-6201/ordinary-reference.npy",mmap_mode="r")
    valid=np.isfinite(a)&np.isfinite(b);delta=(a[valid]-b[valid]).astype(float)
    allr=[]
    for label,x in gpu["paired"].items():
        for model in ("state","action"):
            l=x["geometry_ranking"][model]["least_sensitive_candidates"];r=cpu["paired"][label]["geometry_ranking"][model]["least_sensitive_candidates"]
            allr.append(l==r)
    return dict(identical_real_training_inputs=cpu["fold"]["training_key_sha256"]==gpu["fold"]["training_key_sha256"],
        cpu_resource=read(root/"cpu-resource.json"),same_fold_GPU_wall_s=gpu["end_to_end_fit_and_real_scores_wall_s"],
        same_fold_CPU_wall_s=cpu["end_to_end_fit_and_real_scores_wall_s"],CPU_s_over_GPU_s=cpu["end_to_end_fit_and_real_scores_wall_s"]/gpu["end_to_end_fit_and_real_scores_wall_s"],
        ordinary_predictions_compared=int(valid.sum()),native_scaled_output_RMSE=float(np.sqrt((delta**2).mean())),
        max_absolute_native_scaled_difference=float(np.max(np.abs(delta))),paired_rank_exact_agreement=sum(allr),paired_rank_comparisons=len(allr),
        cpu_solve_residual=cpu["relative_regularized_solve_residual"],gpu_solve_residual=gpu["relative_regularized_solve_residual"])


def summarize_sets(folds):
    result={}
    for seed,score in folds.items():
        cs=score["paired"]
        curv={}
        for kind in ("held","state","action","nominal"):
            v=[a["geometry_ranking"][kind] for a in cs.values()]
            if v:curv[kind]=dict(anchor_count=len(v),mean_true_curvature_regret=float(np.mean([a["mean_measured_curvature_regret_across_ties"] for a in v])),
                       uniquely_predicted=int(sum(a["unique_prediction"] for a in v)),
                       selected_contains_actual_least=int(sum(a["selected_includes_true_min"] for a in v)))
        result[str(seed)]=dict(**score["fold"],kernel_residual=score["relative_regularized_solve_residual"],
            fit_wall_s=score["fit_wall_s"],end_to_end_fit_score_wall_s=score["end_to_end_fit_and_real_scores_wall_s"],
            paired_curvature=curv,ordinary=score["ordinary"])
    return result


def stage(name,capmap,cpu_check):
    folder=STORE/"stages"/name;folder.mkdir(parents=True,exist_ok=True)
    finished=DEST/"stages"/name/"measured-outcome.json"
    if finished.is_file():return
    config=dict(stage=name,caps=capmap,credited_events=sum(capmap.values())*256,registered=clock(),protocol_sha256=digest(CONFIG))
    write(folder/"dataset.json",config)
    start=time.perf_counter();d,anchors,indices=load_set(capmap)
    fold={s:fold_data(d,anchors,s) for s in SEEDS};prepared=time.perf_counter()
    if not all(f["anchors"] for f in fold.values()):raise ValueError("Earned stage has no physical response evidence in a held seed")
    write(folder/"progress.json",dict(state="fitting_real_GPU_folds",at=clock(),actual_credited_events=len(d["obs"]),shapes={str(s):len(f["X"]) for s,f in fold.items()}))
    free,total=torch.cuda.mem_get_info();cap=min(24*GIB,int(.8*free))
    torch.cuda.set_per_process_memory_fraction(cap/total,0)
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    usage=[];result={}
    remaining=list(SEEDS)
    while remaining:
        group=[];required=0
        for s in remaining:
            size=planned_bytes(len(fold[s]["X"]))
            if group and (required+size>cap or cpu_check and SEEDS[0] in group):break
            if size>cap:raise MemoryError(f"Real exact fold requires estimated {size} bytes while admissible GPU budget is {cap}")
            group.append(s);required+=size
        mark=time.perf_counter()
        with ThreadPoolExecutor(len(group)) as t:
            workers={s:t.submit(run_fold,d,fold[s],"cuda",folder/("gpu-"+str(s)),True,cpu_check and s==SEEDS[0]) for s in group}
            for s,future in workers.items():result[s]=future.result()
        torch.cuda.synchronize();usage.append(dict(held_seeds=group,real_kernel_rows=[len(fold[s]["X"]) for s in group],
            wall_with_model_serialization_s=time.perf_counter()-mark,peak_allocated_B=torch.cuda.max_memory_allocated(),peak_reserved_B=torch.cuda.max_memory_reserved()))
        remaining=remaining[len(group):];gc.collect();torch.cuda.empty_cache()
    gpu_done=time.perf_counter()
    write(folder/"progress.json",dict(state="real_GPU_fits_closed_consuming_operators",at=clock(),groups=usage))
    cpu_proc=None
    if cpu_check:
        cpulog=(folder/"cpu-reference.log").open("a")
        cpu_proc=subprocess.Popen([sys.executable,"-u","-m","w62.learning.gpu_response.study","--cpu-reference",name],stdout=cpulog,stderr=subprocess.STDOUT)
    optimizer={}
    for seed in SEEDS:
        learned=read(folder/("gpu-"+str(seed))/"predicted-operators.json")
        q=evaluate(d,indices,fold[seed]["anchors"],learned)
        write(folder/("gpu-"+str(seed))/"optimizer-consumer.json",q);optimizer.update(q)
    if cpu_proc:
        status=cpu_proc.wait();cpulog.close()
        if status:raise RuntimeError(f"Matched real CPU reference exited {status}")
    cpu=compare_cpu(folder) if cpu_check else None
    vectors=[q["updates"]["measured_refit"]["norm_difference_from_archived_step"] for q in optimizer.values()]
    verified_targets=sum(q["updates"]["action"]["within_original_response_budget"] for q in optimizer.values())
    scientific=dict(stage=name,source=ROOT.as_posix(),software=dict(torch=torch.__version__,device=torch.cuda.get_device_name(0),TF32_enabled=torch.backends.cuda.matmul.allow_tf32),
        config=config,data_ingest=read(STORE/"ingest.json") if (STORE/"ingest.json").is_file() else None,
        real_batches=len(indices),actual_unique_physical_acquisition_rows=len(d["obs"]),actual_signed_anchors=len(optimizer),
        raw_physics_steps_reused=sum(read(STORE/"data"/h/f"v{v:03d}.json")["physics_steps_reused"] for h,v in indices),
        signed_physics_steps_reused=sum(a["measurement"]["total_extra_physics_steps"] for a in anchors),additional_native_steps=0,
        formal_updates_added=0,updated_formal_policy_files=[],numerical_device_scope="Independent real-data development. Every scored signed branch came from the excluded learning seed.",
        data_preparation_wall_s=prepared-start,all_gpu_fit_eval_and_model_write_wall_s=gpu_done-prepared,
        GPU_available_before_B=free,registered_process_GPU_headroom_B=cap,GPU_work_groups=usage,
        GPU_peak_allocated_B=torch.cuda.max_memory_allocated(),GPU_peak_reserved_B=torch.cuda.max_memory_reserved(),
        matched_cpu_numerics=cpu,by_seed=summarize_sets(result),optimizer_consumer=dict(anchors=len(optimizer),action_kernel_within_measured_budget=verified_targets,
            measured_refit_max_parameter_difference=float(max(vectors)),actual_suggested_steps=optimizer),
        total_wall_s=time.perf_counter()-start,finished=clock())
    write(finished,scientific)
    write(folder/"progress.json",dict(state="complete",at=clock(),compact=str(finished)))
    print(name,"complete events",len(d["obs"]),"physical anchors",len(optimizer),"GPU GiB",scientific["GPU_peak_allocated_B"]/GIB,flush=True)


def run():
    cfg=freeze_schedule()
    stages=[("matched-01024",{h:4 for h in cfg["ordinary_closed_versions"]},True),("earned-02048-initial",cfg["actual_registered_2048_prefix"],True)]
    stages.extend((f"matched-{n:05d}",{h:n//256 for h in cfg["ordinary_closed_versions"]},False) for n in (2048,4096,8192))
    seen=set()
    while True:
        current=caps();terminal=LEDGER/"training-lifecycle.json"
        pending=False
        for label,targets,benchmark in stages:
            if label in seen:continue
            limits={h:min(v,current[h]) for h,v in targets.items()} if terminal.is_file() else targets
            if any(current[h]<v or any(not (STORE/"data"/h/f"v{i:03d}.json").is_file() for i in range(v)) for h,v in limits.items()):
                pending=True;continue
            if not limits or min(limits.values())==0:continue
            try:stage(label,limits,benchmark);seen.add(label)
            except (MemoryError,torch.cuda.OutOfMemoryError) as e:
                torch.cuda.empty_cache();write(STORE/"gpu-resource-wait.json",dict(stage=label,at=clock(),reason=str(e),free_B=torch.cuda.mem_get_info()[0]));pending=True
        if len(seen)==len(stages) or terminal.is_file() and not pending:break
        time.sleep(25)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cpu-reference");args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    if args.cpu_reference:cpu_reference(args.cpu_reference)
    else:
        with (STORE/"study.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()

