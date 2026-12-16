"""P09 auxiliary S7 replay. The caller owns the job, output folder and top-level result."""

from pathlib import Path

import numpy as np

from .s7_control import (
    LIMIT,
    PARENTS,
    STEPS,
    calibrate,
    configure,
    correct,
    design,
    require,
)

SOURCE = "cb492185223528d1cd6bb95f3f61f1c129f7e9f2"


def completed(job):
    """The source of these artifacts is P08, not the new launch checkout."""
    from p07.common import BASE, POOL, read

    root = BASE / f"MCP-RL-p04-{SOURCE[:12]}"
    lease = read(POOL / (job + ".json"))
    require(
        lease["job"] == job
        and lease["state"] == "ended"
        and lease["exit_code"] == 0
        and Path(lease["runtime"]) == root,
        "invalid P08 lease " + job,
    )
    origin = root / "work/p04" / job
    r = read(origin / "result.json")
    require(r["source"] == SOURCE and r["id"] == job and not r.get("blocked"), "invalid P08 job " + job)
    return origin, r


def source(plan):
    import torch
    from p02x.rigid_train import qualification
    from p03.cmd_common import check_job, provenance
    from p04.e12_eval import NOW_HASH, schedule
    from p07.common import read, sha

    require(qualification()["passed"], "rigid provenance")
    arm, seed, panel = (plan[k] for k in ("arm", "seed", "panel"))
    train, fit = completed(f"P04-dev-P8-fit-{arm}-{seed}")
    old, report = completed(f"P04-dev-P8-e-{arm}-{seed}-{panel}")
    checkpoint = train / "update-000512.pt"
    score = old / "score/cases.npz"
    require(
        fit["training_complete"]
        and fit["actual_arm"] == report["arm"] == arm
        and fit["seed"] == report["seed"] == seed
        and fit["optimizer_steps"] == 16384
        and fit["update"] == 512
        and fit["checkpoint"]["sha256"] == sha(checkpoint)
        and report["checkpoint"] == fit["checkpoint"]["sha256"]
        and report["panel"] == panel
        and report["training"] == train.name
        and report["training_record"] == sha(train / "result.json")
        and report["status"] == "scored"
        and report["physical"] == 384,
        "P08 checkpoint/score link",
    )
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    require(
        state["seed"] == seed
        and state["update"] == 512
        and state["treatment"] == "coupled"
        and state["arm"] == "keep_avg"
        and state["protocol"]["P08_treatment"] == arm
        and state["source_files"] == report["train_source"]
        and all(fit[k] == state[k] == report[k] for k in ("schedule_sha256", "initial_sha256"))
        and all(v == state["source_files"][k] for k, v in provenance().items() if k != "source"),
        "actor, schedule or physics drift",
    )
    cfg = check_job("track", 7321)
    matrix = schedule(panel)
    data = configure(plan, matrix)
    idx = data["world"][:PARENTS] - 64
    with np.load(score, allow_pickle=False) as z:
        require(
            all(np.array_equal(z[k][idx], data[k][:PARENTS]) for k in ("world", "stop", "restart"))
            and int(z["exchange_joint"].sum()) == report["stops"]["exchange_joint"]
            and int(z["fall"].sum()) == report["stops"]["fall"],
            "E12 score drift",
        )
        prior = {k: z[k][idx] for k in ("exchange_joint", "fall", "dense_settled", "first")}
    plan.update(
        checkpoint=report["checkpoint"],
        training_job=train.name,
        training_source=SOURCE,
        old_panel=old.name,
        old_score=sha(score),
        command_sha=report["matrix"],
        driver=sha(Path(__file__)),
        original_action_memory=True,
        calibrated=None,
    )
    if panel == "now":
        require(plan["command_sha"] == NOW_HASH, "E09 reference")
    if plan["family"] == "A":
        path, ctrl = completed(f"P04-dev-P8-e-{arm}-{seed}-now")
        raw = read(path / "raw.json")
        recordings = path / "recordings"
        require(
            ctrl["checkpoint"] == plan["checkpoint"]
            and ctrl["matrix"] == NOW_HASH
            and raw["native_sha"] == sha(recordings / "native500.npz")
            and raw["metrics"]["artifact_sha256"] == sha(recordings / "commands.npz"),
            "no-stop calibration drift",
        )
        plan["calibrated"] = dict(
            job=path.name,
            native=raw["native_sha"],
            worlds=[0, 63],
            commands=raw["metrics"]["artifact_sha256"],
            **calibrate(recordings),
        )
    return cfg, matrix, data, prior, state["actor"]


def make_sensor(sim):
    """Use the original read-only P08 instrumentation on the exact dynamic batch."""
    import torch
    from p02x.gpu import wp
    from p03.cmd_bandwidth import Recorder
    from p08.rigid_sensor import Sensor

    class VariableSensor(Sensor):
        def __init__(self, plant):
            Recorder.__init__(self, plant)
            self.sample.clear()
            n = plant.n
            self.f = wp.zeros((n, 4), dtype=float)
            self.ft = wp.to_torch(self.f)
            self.torque = wp.to_torch(plant.data.actuator_force)
            require(tuple(self.torque.shape) == (n, 12), "actuator order")
            self.sample = {
                k: torch.empty((STEPS * 10, n, width), device="cuda")
                for k, width in (("qpos", 19), ("qvel", 18), ("torque", 12))
            }
            self.warn = torch.empty(STEPS * 10, n, dtype=torch.int32, device="cuda")
            self.w = wp.zeros((n, 4, 9), dtype=float)
            self.ww = wp.to_torch(self.w)
            self.sample["wrench"] = torch.empty((STEPS * 10, n, 4, 9), device="cuda")
            self.check_fz = torch.empty((STEPS * 10, n, 4), device="cuda")

    return VariableSensor(sim)


def physical_state(sim):
    """Mutable integration state plus cached acceleration. Policy memories are added by the caller."""
    from p02x.gpu import wp

    fields = (
        "time qpos qvel act history plastic qacc_warmstart ctrl qfrc_applied xfrc_applied "
        "eq_active mocap_pos mocap_quat userdata qacc tree_asleep"
    )
    state = {}
    for k in fields.split():
        x = getattr(sim.data, k)
        if x is not None and x.size:
            state[k] = wp.to_torch(x)
    required = {"time", "qpos", "qvel", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied"}
    require(
        required <= state.keys() and all(x.shape[0] == sim.n for x in state.values()),
        "incomplete simulator state",
    )
    return state


def restore_prefix(traces, data):
    """Discard non-scientific shadow prefixes. Use only the unmodified branch before each fork."""
    for i in range(PARENTS, len(data["world"])):
        fork = int(data["fork"][i])
        for key in ("qpos", "qvel", "torque", "wrench", "warning"):
            traces[key][: 10 * fork, i] = traces[key][: 10 * fork, i % PARENTS]
        for key in ("raw", "ctrl", "intervention_rad", "enabled"):
            traces[key][:fork, i] = traces[key][:fork, i % PARENTS]


def integrate(out, plan, cfg, matrix, data, weights):
    import torch
    from p03.cmd_common import DT, PHASE, Plant, digest, net, observation
    from p07.common import now, put

    n = plan["positions"]
    arms = len(plan["arms"])
    sim = Plant(n, cfg)
    sim.wp = make_sensor(sim)
    actor = net(12)
    actor.load_state_dict(weights)
    actor.eval()

    def ten(x, dtype=torch.float32):
        return torch.as_tensor(x, device="cuda", dtype=dtype)

    sim.reset(ten(np.ones(n), torch.bool))
    sim.v[:, 1] += ten(data["vy0"])
    q0, v0 = sim.q.clone(), sim.v.clone()
    qfull = sim.q0[None].expand(384, -1).clone()
    vfull = sim.v0[None].expand(384, -1).clone()
    vfull[:, 1] += ten(matrix["vy0"])
    require(
        not matrix["yaw0"].any()
        and digest(
            qfull, vfull, *(matrix[k] for k in ("request", "phases", "omega", "down_N", "bias", "cue"))
        )
        == plan["command_sha"],
        "reference panel identity",
    )
    phase = ten(data["phases"])
    cmd = ten(np.stack((data["request"], data["omega"], data["cue"]), axis=2))
    bias, down = ten(data["bias"]), ten(data["down_N"])
    previous = sim.v[:, 3:6].clone()
    last = torch.zeros((n, 12), device="cuda")
    gyro = torch.zeros(n, device="cuda")
    first = torch.full((n,), STEPS, device="cuda", dtype=torch.long)
    reason = torch.zeros(n, device="cuda", dtype=torch.int32)
    low_seen = torch.zeros(n, device="cuda", dtype=torch.bool)
    age = torch.full((n,), -1, device="cuda", dtype=torch.long)
    release_age = age.clone()
    state = physical_state(sim)
    state.update(
        previous=previous,
        last=last,
        gyro=gyro,
        first=first,
        reason=reason,
        phase=phase,
        low_seen=low_seen,
        stop_age=age,
        release_age=release_age,
    )
    snapshots = {k: torch.empty_like(x[:PARENTS]) for k, x in state.items()}
    snapshot_force = torch.empty((PARENTS, 4), device="cuda")
    idx = torch.arange(n, device="cuda")
    branches = idx // PARENTS
    fork = ten(data["fork"], torch.long)
    raw, target = [torch.empty((STEPS, n, 12), device="cuda") for _ in range(2)]
    delta = torch.zeros((STEPS, n), device="cuda")
    enabled = torch.zeros((STEPS, n, 4), device="cuda", dtype=torch.bool)
    differences = torch.zeros((PARENTS, 2), device="cuda")
    events = {}
    for j in np.unique(data["fork"]):
        to = ten(np.flatnonzero(data["fork"] == j), torch.long)
        events[int(j)] = (to, to % PARENTS, to[: len(to) // arms])
    coeff = {k: ten(v) for k, v in plan["calibrated"]["equations"].items()} if plan["calibrated"] else {}
    checks = []
    with torch.no_grad():
        for j in range(STEPS):
            if j in events:
                to, src, base = events[j]
                for h, key in enumerate(("qpos", "qvel")):
                    x = state[key]
                    differences[base, h] = (
                        (x[to] - x[src]).abs().reshape(arms, len(base), -1).amax((0, 2))
                    )
                for key, x in state.items():
                    snapshots[key][base] = x[base]
                    x[to] = x[src]
                    checks.append((x[to] == x[src]).all())
                snapshot_force[base] = sim.wp.check_fz[10 * j - 1, base]
            obs = observation(
                sim.q[:, 7:] - sim.neutral,
                sim.v[:, 6:],
                0.5 * (sim.v[:, 3:6] + previous),
                gyro,
                last,
                cmd[j],
                phase,
                "track",
            )
            previous.copy_(sim.v[:, 3:6])
            a = actor(obs).tanh()
            if j in events:
                checks.extend([(a[to] == a[src]).all(), (obs[to] == obs[src]).all()])
            # Ages start when public commands change. No access to the future release tick.
            stopped = cmd[j, :, 0] == 0.0
            age.copy_(torch.where(stopped, age + 1, -1))
            pulse = cmd[j, :, 2] > 0.5
            release_age.copy_(torch.where((release_age >= 0) | pulse, release_age + 1, -1))
            if j >= min(events):
                previous_force = sim.wp.check_fz[10 * j - 1]
                previous_force = previous_force[torch.where(j == fork, idx % PARENTS, idx)]
                active = (j >= fork) & (first == STEPS)
                b, gates = correct(
                    plan["family"],
                    a,
                    sim,
                    previous_force,
                    age,
                    release_age,
                    cmd[j],
                    low_seen,
                    phase,
                    active,
                    branches,
                    coeff,
                )
                enabled[j] = gates
            else:
                b = a
            raw[j] = a
            expected = sim.neutral + sim.scale * a
            expected[:, ::3] += bias[j, :, None]
            _, fall, joint, bad, _ = sim.step(b, bias[j], down[j])
            delta[j] = (sim.u - expected.clamp(sim.lo, sim.hi)).abs().amax(1)
            target[j] = sim.u
            if plan["family"] == "B" and j >= min(events):
                xy = sim.wp.sample["qvel"][10 * j : 10 * j + 10, :, :2]
                low_seen |= stopped & ((xy * xy).sum(-1) <= 0.05**2).any(0)
            gyro.add_(DT * (sim.v[:, 5] - cmd[j, :, 1]))
            phase.add_(PHASE)
            last.copy_(a)
            failed = fall | joint | bad
            new = (first == STEPS) & failed
            first[new] = j
            reason[new] = (fall.int() + 2 * joint.int() + 4 * bad.int())[new]
            if bool(failed.any()):
                sim.reset(failed)
                previous[failed] = sim.v[failed, 3:6]
                gyro[failed] = 0.0
                last[failed] = 0.0
            if (j + 1) % 100 == 0:
                put(out / "live.json", {"phase": "S7 physics", "step": j + 1, "at": now()})
    sim.wp.synchronize()
    require(
        sim.wp.count == STEPS * 10 and bool(torch.stack(checks).all()), "state fork or physics clock"
    )
    ferr = float((sim.wp.check_fz - sim.wp.sample["wrench"][:, :, :, 2]).abs().amax())
    require(ferr < 0.001 and float(delta.amax()) <= LIMIT + 1e-6, "force channel or actuation range")
    require(not bool(delta[:, (branches == 0) | (branches == arms - 1)].any()), "modified replica")
    plan.update(
        clone_checks=len(checks),
        fz_error_N=ferr,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    np.savez_compressed(
        out / "snapshots.npz",
        **{k: x.cpu().numpy() for k, x in snapshots.items()},
        pre_copy_max=differences.cpu().numpy(),
        fork=data["fork"][:PARENTS],
        previous_force=snapshot_force.cpu().numpy(),
    )
    tensors = dict(
        sim.wp.sample,
        warning=sim.wp.warn,
        raw=raw,
        ctrl=target,
        enabled=enabled,
        intervention_rad=delta,
        first=first,
        reason=reason,
        q0=q0,
        v0=v0,
    )
    traces = {k: v.cpu().numpy() for k, v in tensors.items()}
    restore_prefix(traces, data)
    return traces


def run(out: Path, family: str, arm: str, seed: int, panel: str) -> dict:
    import torch
    from p07.common import now, put, sha

    from .s7_score import archive, score

    torch.set_num_threads(1)
    out = Path(out)
    plan = design(family, arm, int(seed), panel)
    put(out / "live.json", {"phase": "S7 provenance", "at": now()})
    cfg, matrix, data, prior, weights = source(plan)
    put(out / "plan.json", plan)
    traces = integrate(out, plan, cfg, matrix, data, weights)
    put(out / "live.json", {"phase": "S7 score", "at": now()})
    result = score(out, plan, cfg, data, prior, traces)
    put(out / "live.json", {"phase": "S7 archive", "at": now()})
    archive(out, data, prior, traces)
    put(out / "live.json", {"phase": "S7 completed", "at": now()})
    return dict(
        result,
        family=family,
        arm=arm,
        seed=int(seed),
        panel=panel,
        physical=plan["positions"],
        positions=plan["positions"],
        scientific=plan["scientific"],
        replicas=plan["replicas"],
        native_steps_including_shadow_and_resets=STEPS * plan["positions"] * 100,
        checkpoint=plan["checkpoint"],
        cases_sha256=sha(out / "cases.json"),
    )
