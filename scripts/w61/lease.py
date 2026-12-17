"""Run one W61 physical campaign under the shared D57 slot and resource budget."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

if __package__:
    from .startup_cpu import consumed_ticks, startup_ticks
    from .sampling_cpu_margin import E_PAIR_MARGIN, sampling_pair_margin
else:
    from startup_cpu import consumed_ticks, startup_ticks
    from sampling_cpu_margin import E_PAIR_MARGIN, sampling_pair_margin


POOL = Path(os.environ.get("W61_POOL", "/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool"))
CG = Path("/sys/fs/cgroup")
GIB = 2**30


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def write(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def fields(name):
    return dict(line.split() for line in (CG / name).read_text().splitlines())


CPU_SAMPLE_S = .6


def measure_cpu(startups=None):
    start = time.monotonic()
    cpu = int(fields("cpu.stat")["usage_usec"])
    before = startup_ticks(POOL, startups) if startups else {}
    time.sleep(CPU_SAMPLE_S)
    consumed = consumed_ticks(before)
    final = int(fields("cpu.stat")["usage_usec"])
    end = time.monotonic()
    return dict(cores=(final-cpu)/(end-start)/1e6, sample_s=end-start, end_monotonic=end,
                startup_observed_cores={name: seconds/(end-start) for name, seconds in consumed.items()})


def admission_cpu(occupied_by_job, startups=None):
    """The shared admission lock serializes this file. Keep the same measured 0.6 s CPU window."""
    path=POOL/"w62-admission-cpu-window.json"
    if path.exists():
        reading=json.loads(path.read_text())
        age=time.monotonic()-reading["end_monotonic"]
        if 0<=age<CPU_SAMPLE_S and reading["occupied_by_job"]==occupied_by_job:
            return reading,age,True
    reading=measure_cpu(startups)
    reading["occupied_by_job"]=occupied_by_job
    write(path,reading)
    return reading,0.,False


def resources(cpu_rate=None):
    cores=measure_cpu()["cores"] if cpu_rate is None else cpu_rate
    quota, period = (CG / "cpu.max").read_text().split()
    stat = fields("memory.stat")
    available = int((CG/"memory.max").read_text()) - int((CG/"memory.current").read_text()) + int(stat["inactive_file"])
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True).splitlines()[0].split(",")
    io = float((CG/"io.pressure").read_text().splitlines()[0].split()[1].split("=")[1])
    return dict(total_cpu_cores=cores, quota_cores=int(quota)/int(period), available_ram_gib=available/GIB,
                free_gpu_mib=int(gpu[0]), gpu_util_percent=int(gpu[1]), io_pressure_pct=io,
                scratch_free_gib=shutil.disk_usage(POOL).free/GIB, scratch_free_inodes=os.statvfs(POOL).f_favail)


def w62_cpu_margins(config):
    """Return ordinary ticket headroom and measured headroom for a new final singleton."""
    ordinary = config['spare_cpu']
    measurement = POOL / 'w62-measured-cpu-margin.json'
    if not measurement.is_file():
        return ordinary, ordinary
    row = json.loads(measurement.read_bytes())
    if time.time() - row['wall'] > 28:
        return ordinary, ordinary
    current = min(ordinary, max(2.0, row['margin']))
    # Only the existing six quiet cgroup windows distinguish an awarded 2-core
    # margin from the ordinary setting. Keep one full core for transient activity.
    if row['margin'] == 2.0 and row['ordinary_margin'] > 2.0 and current == 2.0:
        return current, min(current, max(1.0, row['maximum_recent_non_W62'] + 0.5))
    return current, current


def w62_cpu_margin(config):
    return w62_cpu_margins(config)[0]


def current_capacity(config=None):
    if config is None:config=json.loads((POOL/"capacity.json").read_text())
    selection=POOL/"capacity-target.json"
    if not selection.is_file():return config["physical_slots"]
    return min(json.loads(selection.read_text())["target"],config.get("trial_ceiling",config["physical_slots"]))


def claim(args):
    queued=time.monotonic()
    with (POOL/"admission.lock").open("a") as gate, ExitStack() as held:
        fcntl.flock(gate, fcntl.LOCK_EX)
        lock_wait_s=time.monotonic()-queued
        config = json.loads((POOL/"capacity.json").read_text())
        limit=current_capacity(config)
        layout=config.get("cpu_groups")
        if layout is None:
            layout=[config["cpu_ids"][3*n:3*n+3] for n in range(config["physical_slots"])]
        locks, reserved = [], [0., 0., 0.]
        occupied_by_job={}
        startup_claims = {}
        startup_used = {}
        continuation_slot_busy = False
        early_freeze_slot_busy = False
        scratch_claim = 0.
        scratch_gross = 0.
        scratch_credits = {}
        evidence = {}
        credit_path=POOL/"w62-bd-sealed-scratch.json"
        if args.job.startswith("w62-") and credit_path.is_file():
            recorded=json.loads(credit_path.read_bytes())
            if recorded.get("schema")=="w62-bd-original-e600-scratch-completed-chunks-v1":
                evidence=recorded["jobs"]
        p2_credit={}
        p2_proofs={}
        p2_file=POOL/'w63-p2-sealed-arms.json'
        if args.job.startswith('w63-') and p2_file.is_file():
            evidence_p2=json.loads(p2_file.read_bytes())
            if evidence_p2['schema']=='w63_sealed_p2_arms':
                p2_proofs=evidence_p2['jobs']
        # Account for every running lease, including a higher numbered slot
        # draining after a narrower target. Its locks and reservations remain real.
        for n in range(len(layout)):
            lock = (POOL/f"slot-{n}.lock").open("a+")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.seek(0)
                entry = json.loads(lock.read())
                occupied_by_job[entry["job"]]=occupied_by_job.get(entry["job"],0)+1
                continuation_slot_busy |= entry.get('promoted_original_continuation', False)
                early_freeze_slot_busy |= entry.get('promoted_freeze_pair', False)
                if time.time() - entry["start"] < config["startup_s"]:
                    if entry["job"].startswith("w62-"):
                        job_key = entry["job"]
                        startup_claims[job_key] = startup_claims.get(job_key, 0.) + entry["cores"]
                    for i, name in enumerate(("cores", "ram", "gpu")):
                        reserved[i] += entry[name]
                if "scratch_gib" in entry:
                    declared=entry["scratch_gib"]
                else:
                    owner=json.loads((POOL/"jobs"/(entry["job"]+".json")).read_text())
                    declared=owner.get("demand",{}).get("scratch_gib",1.)/owner["slots_requested"]
                scratch_gross+=declared
                effective=declared
                proof=evidence.get(entry["job"])
                if (proof and entry["job"].startswith("w62-bd-") and entry["job"].endswith("-e600") and
                        proof["slot"]==n and proof["slot_started_unix_s"]==entry["start"] and proof["total_declared_GiB"]==declared):
                    # The same filesystem's free space already excludes these durable, closed chunks.
                    # Keep at least the entire largest completed reference output as future headroom.
                    credited=min(proof["credited_B"],proof["eligible_native_allocated_B"],
                                 max(0,int(declared*GIB)-proof["historical_entire_run_held_as_remaining_floor_B"]))
                    effective=declared-max(0,credited)/GIB
                    scratch_credits[entry["job"]]=dict(slot=n,credited_B=max(0,credited),remaining_GiB=effective)
                p2=p2_proofs.get(entry["job"])
                if (p2 and entry["job"].startswith("w63-p2-ac-") and p2["slot"]==n
                        and p2["slot_started_unix_s"]==entry["start"] and p2["declared_gib"]==declared):
                    p2_credit[entry["job"]]=p2["credited_bytes"]/GIB
                scratch_claim+=effective
                lock.close()
            else:
                if n>=limit:lock.close()
                else:
                    held.enter_context(lock)
                    locks.append((n,lock))
        free_count=max(0,min(len(locks),limit-sum(occupied_by_job.values())))
        sensing=time.monotonic()
        if args.job.startswith("w62-"):
            cpu,age,reused=admission_cpu(occupied_by_job, startup_claims)
            startup_used = {name: min(observed, startup_claims[name])
                            for name, observed in cpu.get('startup_observed_cores', {}).items() if name in startup_claims}
            # RAM, VRAM, IO, scratch and all occupied/reserved slots are read for this claimant.
            snap=resources(cpu["cores"])
            snap.update(cpu_measurement_interval_s=cpu["sample_s"],cpu_measurement_age_s=age,
                        same_occupancy_cpu_window_reused=reused,admission_lock_wait_s=lock_wait_s,
                        sensor_query_s=time.monotonic()-sensing)
        else:
            snap=resources()
        snap.update(physical_slot_target=limit,physical_slots_occupied=sum(occupied_by_job.values()),
                    assignable_physical_slots=free_count)
        snap["scratch_claims_gib"] = scratch_claim
        if args.job.startswith("w62-"):
            snap.update(scratch_gross_slot_commitments_gib=scratch_gross,verified_written_native_credit_gib=scratch_gross-scratch_claim,
                        verified_written_native_credit_by_live_holder=scratch_credits)
        available_cpu = snap["quota_cores"]-snap["total_cpu_cores"]-config["spare_cpu"]-reserved[0]
        fresh_margin, final_margin = (w62_cpu_margins(config) if args.job.startswith('w62-')
                                      else (config['spare_cpu'], config['spare_cpu']))
        occupied_e = sum(n for name, n in occupied_by_job.items() if name.startswith('w62-e-streams-'))
        pair_margin = sampling_pair_margin(POOL, fresh_margin, occupied_e) if args.job.startswith('w62-') else fresh_margin
        snap.update(measured_new_W62_margin_cores=fresh_margin, E_pair_cpu_margin_cores=pair_margin,
                    formal_single_cpu_margin_cores=final_margin,
                    admission_startup_reserved_cores=reserved[0],
                    startup_cpu_in_cgroup_sample=startup_used)
        available_ram = snap["available_ram_gib"]-config["spare_ram_gib"]-reserved[1]
        available_gpu = snap["free_gpu_mib"]-config["spare_gpu_mib"]-reserved[2]
        available_disk = snap["scratch_free_gib"]-config["spare_scratch_gib"]-scratch_claim
        p2_released=sum(p2_credit.values())
        if args.job.startswith('w63-'):
            snap.update(w63_gross_commitments_gib=scratch_gross,w63_sealed_arm_credit_gib=p2_released,
                        w63_sealed_arm_by_live_holder=p2_credit,
                        w63_remaining_commitments_gib=scratch_claim-p2_released,
                        w63_available_for_new_commitments_gib=available_disk+p2_released)
        if not free_count or snap["io_pressure_pct"]>config["max_io_pressure_pct"] or snap["scratch_free_inodes"]<config["spare_inodes"]:
            return None, snap
        waiting=[];pair_policy_owners=set();responses=[]
        peer_versions = {}
        eligible_exec = []
        ordinary_pairs = {}
        freeze_candidates = []
        eligible_continuations = []
        compatible_mechanisms = {}
        paired_openings = {}
        registered_order = {}
        comparison_methods = ("PPO", "SPO", "E-Fisher", "E-nominal")
        reservable_curves=set()
        waiting_on_second_core=[]
        sampling_target=POOL/'w62-sampling-target.json'
        target = (json.loads(sampling_target.read_bytes())['preferred_active_E_collectors']
                  if args.job.startswith('w62-') and sampling_target.is_file() else 0)
        for row in (POOL/"jobs").glob("*.json"):
            job=json.loads(row.read_text())
            # A collect ticket for version v uses the checkpoint earned by the previous update.
            # Keep measurements within the same immutable runtime and paired training seed.
            if target and job["job"].startswith("w62-e-streams-") and job["slots_requested"] == 2:
                command = job["command"]
                if Path(command[1]).name == "split_budget.py" and command[-4] == "collect":
                    method, seed, version = command[-3:]
                    if method in comparison_methods:
                        peers = peer_versions.setdefault((job["runtime"], seed), {})
                        peers[method] = max(peers.get(method, -1), int(version))
            if job["state"]!="waiting" or not Path(f"/proc/{job['owner_pid']}").exists():
                continue
            demands=job.get("demand",dict(cores=job['slots_requested'],ram_gib=2*job['slots_requested'],gpu_mib=0,scratch_gib=1))
            # Each existing ticket retains the admission semantics that its own waiting process can execute.
            # Once the original full-reservation rule can supply it, its original FIFO timestamp wins.
            supports_sealed=(job.get("scratch_accounting")=="verified_closed_bd_e600_chunks" or
                             "verified_written_native_credit_gib" in job.get("resource_sample",{}))
            disk_for_ticket=(available_disk if supports_sealed else
                             snap["scratch_free_gib"]-config["spare_scratch_gib"]-scratch_gross)
            if job.get("scratch_accounting")=="w63_sealed_p2_arms":
                disk_for_ticket=available_disk+p2_released
            room_for_ticket=available_cpu
            # W63 probes the next physical width only after observed query throughput.
            # The claim reads the same kernel locks and all native resource commitments.
            if args.job.startswith('w63-') and job.get('w63_dedicated_headroom'):
                evidence=POOL/'w62-measured-cpu-margin.json'
                if evidence.is_file():
                    window=json.loads(evidence.read_bytes())
                    if (0<=time.time()-window['wall']<30 and window['cgroup_cpu_PSI_avg10']<2
                            and window['throttled_period_fraction']<.03 and window['margin']<=2):
                        # The six-window quiet reading also exposes measured non-research load.
                        # Probe 1.5 spare cores only while the whole cgroup is unthrottled.
                        spare=1.5 if (window['throttled_period_fraction']==0 and window['cgroup_cpu_PSI_avg10']<.5
                                and window['maximum_recent_non_W62']<=.5) else 2.
                        room_for_ticket+=max(0.,config['spare_cpu']-spare)
                        snap['W63_measured_spare_cores']=spare
            if job.get('net_startup_cpu'):
                room_for_ticket += sum(startup_used.values())
            if job.get('cpu_margin_policy')=='measured_dedicated_W62':
                room_for_ticket+=config['spare_cpu']-fresh_margin
                if job.get('E_pair_cpu_policy') == E_PAIR_MARGIN and job['slots_requested'] == 2 and demands['cores'] == 2:
                    room_for_ticket += fresh_margin - pair_margin
                elif job.get('formal_single_quiet_cpu') and job['slots_requested'] == 1:
                    room_for_ticket += fresh_margin - final_margin
            resources_ready = (available_ram >= demands["ram_gib"] and
                               (not demands["gpu_mib"] or available_gpu >= demands["gpu_mib"]) and disk_for_ticket >= demands["scratch_gib"])
            if (resources_ready and occupied_e < target and free_count >= 2
                    and job["job"].startswith("w62-e-streams-") and job["slots_requested"] == demands["cores"] == 2
                    and job.get("real_sampling_admission") == "w62-atomic-pair-target-v1" and 1 <= room_for_ticket < 2):
                waiting_on_second_core.append(job["job"])
            if resources_ready and room_for_ticket>=demands["cores"]:
                if job.get('curve_yields_second_core'):
                    reservable_curves.add(job["job"])
                waiting.append((job["registered"],job["job"],job["slots_requested"]))
                if job.get('same_wave_E30') and job['slots_requested'] == 1:
                    wave = (job['runtime'], job['job'].split('-v032-', 1)[0], job['registered'])
                    paired_openings.setdefault(wave, []).append(waiting[-1])
                if job.get("yields_to_earned_original") and job["slots_requested"] == 1:
                    compatible_mechanisms[job["job"]] = job["runtime"]
                    registered_order[job["job"]] = job["registered"]
                predecessor = job.get("earned_original_predecessor")
                if predecessor and job["slots_requested"] == 1:
                    eligible_continuations.append((waiting[-1], job["runtime"], predecessor))
                if target and job["slots_requested"] == 2 and job["job"].startswith("w62-e-streams-"):
                    method, seed, version = job["command"][-3:]
                    if method in comparison_methods and job["command"][-4] == "collect":
                        ordinary_pairs[job["job"]] = (job["runtime"], int(version))
                        if job.get("early_freeze_pair"):
                            freeze_candidates.append((-int(version), waiting[-1], job["runtime"]))
                if job.get("critical_E_exec_pair") and job["slots_requested"] == 2:
                    _, seed, version = job["command"][-3:]
                    eligible_exec.append((waiting[-1], job["runtime"], seed, int(version)))
                if job.get('response_credit_priority') and job['slots_requested'] == 1:
                    responses.append(waiting[-1])
                if job.get('real_sampling_admission')=='w62-atomic-pair-target-v1':
                    pair_policy_owners.add(job['job'])
        if waiting_on_second_core and reservable_curves and not any(t[1].startswith('w62-e-streams-') for t in waiting):
            waiting = [t for t in waiting if t[1] not in reservable_curves]
            snap['curve_cpu_yield'] = dict(waiting_pairs=waiting_on_second_core, eligible_curves=sorted(reservable_curves))
        if not waiting:
            return None,snap
        fifo=min(waiting)
        _,first,width=fifo
        favor_pair=False
        if target:
            occupied_E=occupied_e
            pairs=sorted(t for t in waiting if t[2]==2 and t[1].startswith('w62-e-streams-'))
            if occupied_E<target and pairs:
                oldest=pairs[0]
                # A predecessor that began with the FIFO-only launcher can act only
                # when FIFO grants its turn. Never defer a different owner to an
                # older Python process that could not accept the preferred grant.
                compat=(oldest[1] in pair_policy_owners or oldest==fifo)
                if compat and first.startswith('w62-'):
                    _,first,width=oldest;favor_pair=True
            # A completed E-exec collection cannot update until its physical response returns.
            # Admit one such singleton when it leaves room for the preferred pair or fills a
            # lone vacancy ahead of a running pair's atomic release.
            response_active = any(name.startswith('w62-e-response-') for name in occupied_by_job)
            pair_room = not favor_pair or free_count >= 3 or (free_count == 1 and occupied_E >= 2)
            if responses and not response_active and first.startswith('w62-') and pair_room:
                prior = first
                _,first,width = min(responses)
                favor_pair = False
                snap['E_response_credit_admission'] = dict(selected=first, prior_ticket=prior,
                                                           free_slots=free_count, active_E_collectors=occupied_E)
            # Reassign only an already-eligible E collection pair. Compatible new owners
            # can claim their own tickets; the normal single-response and old FIFO grants stand.
            if (width == 2 and free_count >= 2 and first in pair_policy_owners
                    and first.startswith("w62-e-streams-") and not first.startswith("w62-e-streams-e-exec-")
                    and not any(name.startswith("w62-e-streams-e-exec-") for name in occupied_by_job)):
                for ticket, runtime, seed, version in sorted(eligible_exec):
                    peers = peer_versions.get((runtime, seed), {})
                    if len(peers) == len(comparison_methods) and version < min(peers.values()):
                        snap["critical_E_exec_admission"] = dict(
                            selected=ticket[1], prior_ticket=first, seed=seed, version=version,
                            same_seed_registered_peer_versions=peers, free_slots=free_count)
                        _, first, width = ticket
                        break
            if width == 2 and free_count >= 2 and first in ordinary_pairs and not early_freeze_slot_busy:
                runtime, prior_version = ordinary_pairs[first]
                candidates = [row for row in freeze_candidates if row[2] == runtime and -row[0] > prior_version]
                if candidates:
                    # A frozen head releases eight history windows and two original stage chains.
                    ledger = Path(runtime)/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning/w62-e-b0-execution-v1'
                    frozen = {p.parent.name for p in ledger.glob('*/freeze-08192.json')}
                    leading = max((v for (root, seed), methods in peer_versions.items() if root == runtime
                                   for method, v in methods.items() if f'{method.lower()}-s{seed}' not in frozen), default=-1)
                    rank, ticket, _ = min(candidates)
                    if len(frozen)*10 < limit and -rank == leading:
                        snap["early_frozen_evaluation_release"] = dict(selected=ticket[1], prior_ticket=first,
                            version=leading, prior_version=prior_version, heads_already_frozen=sorted(frozen),
                            free_slots=free_count, count_criterion="earned event version only")
                        _, first, width = ticket
            if width == 1 and first in compatible_mechanisms and not continuation_slot_busy:
                for ticket, runtime, predecessor in sorted(eligible_continuations):
                    if runtime == compatible_mechanisms[first]:
                        snap["earned_original_continuation_admission"] = dict(
                            selected=ticket[1], deferred_mechanism=first, predecessor=predecessor)
                        _, first, width = ticket
                        break
            # Tickets are dated to whole seconds. When the same freeze registers
            # both E30s and its eight windows together, don't put B's four-stage
            # chain behind all A windows just because the case name sorts later.
            if width == 1 and first in compatible_mechanisms:
                wave = (compatible_mechanisms[first], first.split('-v032-', 1)[0], registered_order[first])
                openings = paired_openings.get(wave)
                if openings:
                    ticket = min(openings)
                    snap['same_freeze_original_opening'] = dict(selected=ticket[1], deferred_window=first,
                                                               registered=wave[2])
                    _, first, width = ticket
            snap.update(preferred_active_E_collectors=target,occupied_E_collectors=occupied_E,
                        E_pair_priority_applied=favor_pair,selected_eligible_ticket=first)
        if first!=args.job or free_count<width:
            # A currently running atomic pair releases two physical slots together.
            # A free single can do eligible work now; the old waiting pair keeps
            # priority as soon as two slots are available. With only singleton
            # holders, retain the vacancy to assemble the pair as before.
            running_pair=next((name for name,count in occupied_by_job.items() if count==2),None)
            singles=sorted(job for job in waiting if job[2]==1)
            backfill=(not favor_pair and free_count==1 and width==2 and args.slots==1 and running_pair and singles and singles[0][1]==args.job)
            if not backfill:
                if free_count<width:snap["assembling_pair"]=first
                return None,snap
            snap["single_vacancy_used"]=dict(oldest_pair=first,already_running_atomic_pair=running_pair,
                                             available_physical_slots=1,used_by_single=args.job)
        chosen=locks[:args.slots]
        groups=[layout[n] for n,_ in chosen]
        granted_cores=args.cores
        if getattr(args,"max_column_workers",1)>1:
            # The genuine two-collector job still takes exactly two flocks. Choose
            # in-process helper cores only from the freshly measured remaining quota.
            width=args.max_column_workers if available_cpu>=args.max_column_workers*args.slots and all(len(g)>=args.max_column_workers for g in groups) else 1
            granted_cores=max(args.cores,width*args.slots)
            snap.update(column_workers_per_collector=width,granted_cpu_cores=granted_cores)
        for n, lock in chosen:
            lock.seek(0)
            lock.truncate()
            promoted = snap.get('earned_original_continuation_admission', {}).get('selected') == args.job
            json.dump(dict(job=args.job, start=time.time(), promoted_original_continuation=promoted,
                           promoted_freeze_pair=(snap.get("early_frozen_evaluation_release", {}).get("selected") == args.job),
                           cores=granted_cores/args.slots,
                           ram=args.ram_gib/args.slots, gpu=args.gpu_mib/args.slots,
                           scratch_gib=args.scratch_gib/args.slots), lock)
            lock.flush()
        # Preserve exactly the selected locks until the entire child group returns.
        for _, lock in locks[args.slots:]:
            lock.close()
        return (held.pop_all(), chosen, groups), snap


def legacy_public_target(args, command, previous):
    """Pin only this W62 historical-goal evaluation to the registered scorer/actor task input."""
    if (not args.job.startswith("w62-e-final-") or args.runtime.resolve().name!="93c793039076" or
            len(command)!=9 or command[1:3]!=["-m","w62.learning.final"] or
            command[-2] not in ("short","recovered") or command[-1] not in ("U1","U2")):
        return None
    import hashlib
    if previous and previous.get("legacy_public_target"):
        fixed=previous["legacy_public_target"]
    else:
        registration=json.loads((POOL/"w62-e-legacy-public-goal.json").read_text())
        if Path(registration["training_runtime"]).resolve()!=args.runtime.resolve():
            raise ValueError("Declared legacy actor runtime differs from the original frozen head")
        fixed=dict(evaluator=registration["evaluator"],runtime=registration["evaluator_runtime"],
            entry=registration["entry"],entry_sha256=registration["entry_sha256"],
            public_world_key=registration["goal_keys"][command[-1]])
    if hashlib.sha256(Path(fixed["entry"]).read_bytes()).hexdigest()!=fixed["entry_sha256"]:
        raise ValueError("Registered legacy evaluation entry changed")
    return fixed



def earned_original_predecessor(runtime, command):
    """Identify the passed native receipt for the immediately preceding stage of this frozen actor."""
    method, seed, version, case, stage, condition = command[3:]
    preceding = {"E60": "E30", "E300": "E60", "E600": "E300"}.get(stage)
    if not preceding:
        return None
    head = f"{method.lower()}-s{seed}"
    study = runtime / "results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning/w62-e-b0-execution-v1"
    freeze_file = study / head / "freeze-08192.json"
    proof_file = (study / "final-evaluation" / head /
                  f"w62-e-final-{head}-v{int(version):03d}-{case.lower()}-{preceding.lower()}-{condition}-physical.json")
    if not freeze_file.is_file() or not proof_file.is_file():
        return None
    freeze = json.loads(freeze_file.read_bytes())
    proof = json.loads(proof_file.read_bytes())
    if (freeze["method"] == method and freeze["seed"] == int(seed) and freeze["cumulative_used"] == 8192
            and proof.get("head") == head and proof.get("case") == case and proof.get("stage") == preceding
            and proof.get("condition") == condition and proof.get("stage_status") == "passed"
            and proof.get("qualification_usable") and proof.get("actor_sha256") == freeze["new_checkpoint_sha256"]):
        return dict(file=str(proof_file), stage=preceding, actor_sha256=proof["actor_sha256"])
    return None


def original_staged_route(args, command, previous):
    """Pin earned W62 frozen heads to their registered single/continuous native mission."""
    if (args.runtime.resolve().name!="93c793039076" or len(command)!=9 or
            command[1:3]!=["-m","w62.learning.final"] or command[5]!="32" or
            command[-2] not in ("E30","E60","E300","E600") or command[-1]!="nominal"):
        return None
    method,seed=command[3:5]
    if method not in ("PPO","SPO","E-Fisher","E-nominal","E-exec") or seed not in ("6201","6202","6203"):
        return None
    if not args.job.startswith(f"w62-e-final-{method.lower()}-s{seed}-v032-"):
        return None
    import hashlib
    if previous and previous.get("original_staged_route"):
        fixed=previous["original_staged_route"]
    else:
        registration=json.loads((POOL/"w62-e-original-staged-route.json").read_text())
        if Path(registration["training_runtime"]).resolve()!=args.runtime.resolve():
            raise ValueError("Native qualification must load its own frozen W62 actor")
        fixed=dict(evaluator=registration["evaluator"],runtime=registration["evaluator_runtime"],entry=registration["entry"],
                   entry_sha256=registration["entry_sha256"],mission="long" if command[-2] in ("E300","E600") else "single")
    if hashlib.sha256(Path(fixed["entry"]).read_bytes()).hexdigest()!=fixed["entry_sha256"]:
        raise ValueError("Registered native qualification entry changed")
    return fixed


def material_execution(args, command, previous):
    """Bind only immutable W61 E collector jobs to a measured CPU implementation."""
    if previous is not None:return previous.get("material_execution")
    marker=POOL/"e-cpu-execution.json"
    if not marker.is_file() or len(command)<4 or command[1]!="-u":return None
    config=json.loads(marker.read_text());runtime=config["runtime"];root=Path(runtime["root"])
    if args.runtime.resolve()!=root:return None
    second=POOL/"e-physics-execution-v2.json"
    modes=json.loads(second.read_text()) if second.is_file() else {}
    def selected(role):
        if modes.get(role+"_enabled"):return modes.get("role_runtimes",{}).get(role,modes["runtime"])
        return runtime if config[role+"_enabled"] else None
    source=Path(command[2]).resolve()
    if args.job.startswith("w61-e61-hybrid-m1-01-"):
        if source==root/"scripts/w61/resume_learning_batch.py" and command[3]=="resume":
            # A supplemental episode belongs to its original attempted batch.
            original=POOL/"jobs"/(args.job.removesuffix("-solver-continuation")+".json")
            return json.loads(original.read_text()).get("material_execution")
        if source==root/"scripts/w61/learning/campaign.py" and command[3]=="paired" and command[-1]=="train":
            return selected("training")
        if source==root/"scripts/w61/evaluation_physics.py" and command[3]=="curve":
            return selected("curve")
    if source!=root/"scripts/w61/evaluation_physics.py" or command[3]!="native" or len(command)!=10:return None
    method,seed,version=command[4:7]
    if version!="32":return None
    head=f"w61-e-final-{method.lower()}-s{seed}-v032"
    if not args.job.startswith(head+"-"):return None
    pins=POOL/"frozen-material-execution";pins.mkdir(exist_ok=True)
    with (pins/(head+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pin=pins/(head+".json")
        if pin.exists():return json.loads(pin.read_text())["material_execution"]
        jobs=sorted((POOL/"jobs").glob(head+"-*.json"))
        chosen=json.loads(jobs[0].read_text()).get("material_execution") if jobs else selected("native")
        write(pin,dict(head=head,material_execution=chosen,registered=stamp()))
        return chosen



def offer_newly_frozen_head(args,command):
    """Let the existing frozen dispatcher register its first long before a replacement E pair."""
    if (args.slots!=2 or not args.job.startswith("w61-e61-hybrid-m1-01-") or
        len(command)<4 or command[3] not in ("paired","curve")):return None
    root=args.runtime.resolve()
    data=root/"results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/e61-hybrid-m1-01"
    # One observed dispatch cycle (8 s polling plus admission). The bound is
    # local to ranking two newly ready jobs, with no effect on run lifetimes.
    began=time.time();pending={}
    for receipt in data.glob("*-s6*/train-031.json"):
        modified=receipt.stat().st_mtime
        if began-modified>10.:continue
        row=json.loads(receipt.read_text())
        if row.get("status")=="updated" and row.get("used")==8192:pending[receipt.parent.name]=modified
    if not pending:return None
    dispatcher=root/"work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01/parallel-final/live.json"
    if not dispatcher.is_file():return None
    pid=json.loads(dispatcher.read_text()).get("pid")
    process=Path("/proc")/str(pid)/"cmdline"
    if not process.is_file() or b"final_dispatch.py" not in process.read_bytes():return None
    released={};jobs=POOL/"jobs"
    while pending:
        for head,modified in list(pending.items()):
            names=[p.stem for p in jobs.glob("w61-e-final-"+head+"-v032-*") if p.suffix==".json" and ("-short-" in p.name or "-recovered-" in p.name)]
            if names or time.time()>=modified+10.:
                released[head]=names;del pending[head]
        if pending:time.sleep(.12)
    return dict(observed_ready_unix=began,registered_first_long=released,wait_s=time.time()-began)


def w62_sampling_implementation(args, command, previous):
    if previous is not None:
        return previous.get('w62_m1_execution')
    if not args.job.startswith(('w62-e-streams-','w62-e-response-','w62-e-curve-')):
        return None
    registration=POOL/'w62-production-execution.json'
    if not registration.is_file():
        return None
    spec=json.loads(registration.read_bytes())
    if str(args.runtime.resolve()) != spec['runtime']:
        return None
    if args.job.startswith('w62-e-curve-'):
        if command[1:3] == ['-m', 'w62.learning.collect'] and '--role' in command and command[command.index('--role') + 1] == 'curve':
            return spec['implementation']
        return None
    if Path(command[1]).name!='split_budget.py':
        return None
    action,method,seed,version=command[-4:]
    if action=='collect':
        if int(version)>=spec['first_new_training_version'][method.lower()+'-s'+seed]:
            return spec['implementation']
    elif action=='measure' and method=='E-exec':
        # Every native response branch reproduces its own collected version's implementation.
        training=args.job.replace('w62-e-response-','w62-e-streams-',1)
        return json.loads((POOL/'jobs'/(training+'.json')).read_bytes()).get('w62_m1_execution')
    return None


def main(args):
    # Future frozen workers own an independent process session. An administrative
    # dispatcher may drain or exit without delivering a terminal hangup to them.
    if args.job.startswith("w61-e-final-") and os.getpgrp()!=os.getpid() and os.getsid(0)!=os.getpid():
        os.setsid()
    jobs = POOL/"jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    record = jobs/(args.job+".json")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    with (jobs/(args.job+".lock")).open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        prev=None
        if record.exists():
            prev = json.loads(record.read_text())
            if prev["command"] != command or prev["runtime"] != str(args.runtime.resolve()):
                raise ValueError("Job identity already belongs to a different command or runtime")
            if prev["state"] == "ended":
                return prev["exit_code"]
            if prev["state"] == "running":
                raise RuntimeError("Previous lease owner exited during this run; inspect its original before resuming")
        frozen_offer=offer_newly_frozen_head(args,command) if prev is None else prev.get("frozen_offer_handoff")
        data = dict(job=args.job, runtime=str(args.runtime.resolve()), command=command, slots_requested=args.slots,
                    registered=stamp(), owner_pid=os.getpid(), state="waiting", deadline=None,
                    wall_deadline_enabled=False, kill_on_conversation_end=False)
        if prev and prev['state']=='waiting':data['registered']=prev['registered']
        if args.job.startswith('w63-'):data['w63_dedicated_headroom']=True
        if args.job.startswith(("w63-EF3-","w63-E3-","w63-F3-","w63-video-E3-","w63-video-F3-")):
            data["scratch_accounting"]="w63_sealed_p2_arms"
        if args.job.startswith("w62-"):data["scratch_accounting"]="verified_closed_bd_e600_chunks"
        if args.job.startswith('w62-') and (prev is None or prev.get('cpu_margin_policy')=='measured_dedicated_W62'):
            data['cpu_margin_policy']='measured_dedicated_W62'
            final_kinds = ('w62-e-final-', 'w62-e-history-', 'w62-f16-v4-final-', 'w62-f16-v4-factorial-')
            if args.slots == 1 and args.job.startswith(final_kinds) and (prev is None or prev.get('formal_single_quiet_cpu')):
                data['formal_single_quiet_cpu'] = True
        if args.job.startswith('w62-') and (prev is None or prev.get('real_sampling_admission')=='w62-atomic-pair-target-v1'):
            data['real_sampling_admission']='w62-atomic-pair-target-v1'
        if args.job.startswith('w62-e-streams-') and args.slots == 2 and (prev is None or prev.get('E_pair_cpu_policy') == E_PAIR_MARGIN):
            data['E_pair_cpu_policy'] = E_PAIR_MARGIN
        if (args.job.startswith('w62-e-streams-e-exec-') and args.slots == 2
                and Path(command[1]).name == "split_budget.py" and command[-4:-2] == ["collect", "E-exec"]
                and (prev is None or prev.get("critical_E_exec_pair"))):
            data["critical_E_exec_pair"] = True
        if args.job.startswith('w62-e-response-e-exec-') and args.slots == 1 and (prev is None or prev.get('response_credit_priority')):
            data['response_credit_priority'] = True
        if args.job.startswith('w62-e-curve-') and args.slots == 1 and (prev is None or prev.get('curve_yields_second_core')):
            data['curve_yields_second_core'] = True
        if (args.job.startswith('w62-e-streams-') and args.slots == 2
                and command[-4:-3] == ['collect'] and command[-3] in ('PPO','SPO','E-Fisher','E-nominal')
                and (prev is None or prev.get('early_freeze_pair'))):
            data['early_freeze_pair'] = True
        if args.job.startswith('w62-') and (prev is None or prev.get('net_startup_cpu')):
            data['net_startup_cpu'] = True
        if frozen_offer:data["frozen_offer_handoff"]=frozen_offer
        backend=material_execution(args,command,prev)
        args.max_column_workers=backend.get("max_column_workers",1) if backend else 1
        executed=[*command[:2],backend["driver"],*command[2:]] if backend else command
        legacy=legacy_public_target(args,command,prev)
        if legacy is not None:
            executed=[command[0],legacy["entry"],*command[3:]]
            data.update(legacy_public_target=legacy,executed_command=executed)
        original=original_staged_route(args,command,prev)
        if original is not None:
            executed=[command[0],original["entry"],*command[3:]]
            data.update(original_staged_route=original,executed_command=executed)
        if args.slots == 1 and (original or legacy) and command[5] == "32":
            if prev is None and original:
                predecessor = earned_original_predecessor(args.runtime.resolve(), command)
                if predecessor:
                    data["earned_original_predecessor"] = predecessor
            elif prev is None and legacy and command[3] in ("PPO", "SPO", "E-Fisher", "E-nominal", "E-exec"):
                data["yields_to_earned_original"] = True
            elif prev:
                for key in ("earned_original_predecessor", "yields_to_earned_original"):
                    if key in prev:
                        data[key] = prev[key]
        if (original and command[5] == '32' and command[-2:] == ['E30','nominal']
                and (prev is None or prev.get('same_wave_E30'))):
            data['same_wave_E30'] = True
        if (legacy or original) and command[5] == '32' and command[3] in ('PPO','SPO','E-Fisher','E-nominal','E-exec'):
            marker=POOL/'w62-frozen-e-physics.json'
            native=prev.get('w62_frozen_e_physics') if prev is not None else (
                json.loads(marker.read_bytes()) if marker.is_file() else None)
            if native and executed[1] in native['routes']:
                executed=[executed[0],native['entry'],args.job,*executed[1:]]
                data.update(w62_frozen_e_physics=native,executed_command=executed)
        if backend:
            recorded=prev.get("within_pair_continuation") if prev is not None else None
            registration=POOL/"e-within-pair-execution.json"
            if (prev is None and registration.is_file() and args.job.startswith("w61-e61-hybrid-m1-01-")
                    and Path(command[2]).resolve()==Path(backend["root"])/"scripts/w61/learning/campaign.py"
                    and command[3]=="paired" and command[-1]=="train"):
                recorded=json.loads(registration.read_text())
            if recorded:
                import hashlib
                if hashlib.sha256(Path(recorded["wrapper"]).read_bytes()).hexdigest()!=recorded["sha256"]:
                    raise ValueError("Registered paired continuation launcher changed")
                executed=[*executed[:2],recorded["wrapper"],*executed[2:]]
                data["within_pair_continuation"]=recorded
            data.update(material_execution=backend,executed_command=executed)
        exact=w62_sampling_implementation(args,command,prev)
        if exact:
            executed=[executed[0],'-u',exact['launcher'],*executed[1:]]
            data.update(w62_m1_execution=exact,executed_command=executed)
        data["demand"]=dict(cores=args.cores,ram_gib=args.ram_gib,gpu_mib=args.gpu_mib,scratch_gib=args.scratch_gib)
        write(record,data)
        while True:
            leased, snap = claim(args)
            data.update(resource_sample=snap, sampled=stamp())
            write(record,data)
            if leased:
                break
            time.sleep(12)
        holding, chosen, groups = leased
        with holding:
            ids = [n for n,_ in chosen]
            cpus = ",".join(str(c) for group in groups for c in group)
            fd = tuple(handle.fileno() for _,handle in chosen)
            env = dict(os.environ, W61_SLOTS=",".join(map(str,ids)), W61_PAIR_CPUS=json.dumps(groups),
                       S1_W58_PAIR_CPUS=json.dumps(groups), S1_W59_PAIR_CPUS=json.dumps(groups),
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
            if exact:
                env.update(W62_M1_LEASE=args.job,W62_M1_RUNTIME=str(args.runtime.resolve()))
            if backend:env.update(W61_EXACT_BUILD=backend["build"],W61_EXACT_ROOT=backend["root"])
            if args.max_column_workers>1:
                granted=snap["column_workers_per_collector"]
                env.update(W61_COLUMN_WORKERS=str(granted),OMP_WAIT_POLICY="PASSIVE",GOMP_SPINCOUNT="1000")
                data.update(column_workers_per_collector=granted,granted_cpu_cores=snap["granted_cpu_cores"])
            child = subprocess.Popen(["taskset","-c",cpus,*executed], cwd=args.runtime, env=env, pass_fds=fd)
            data.update(state="running", pid=child.pid, slots=ids, cpu_groups=groups, started=stamp())
            write(record,data)
            rc = child.wait()
            child_exited = time.time()
        # The physical flocks have been returned; the outer job lock still binds
        # this one definitive receipt to its native process and immutable job ID.
        released = time.time()
        write(record,dict(data,state="ended",exit_code=rc,ended=stamp(),child_exited_unix=child_exited,
                          slots_released_unix=released))
        return rc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",required=True,type=Path)
    parser.add_argument("--job",required=True)
    parser.add_argument("--slots",required=True,type=int,choices=(1,2,3))
    parser.add_argument("--cores",type=float,default=1.)
    parser.add_argument("--ram-gib",type=float,default=2.)
    parser.add_argument("--gpu-mib",type=int,default=0)
    parser.add_argument("--scratch-gib",type=float,default=1.)
    parser.add_argument("command",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    # Only P11 three-lane simulations can reserve three distinct physical groups.
    # The common admission lock, CPU margins, FIFO and capacity are unchanged.
    if args.slots==3 and not (args.job.startswith(("P04-dev-PX11-control-","P04-dev-PX11H-control-"))
                              and args.job.endswith("-w3") and args.cores==3
                              and args.gpu_mib==0 and args.command[-2:]==["p11.worker",args.job]):
        parser.error("three slots reserved for P11 CPU controls")
    sys.exit(main(args))
