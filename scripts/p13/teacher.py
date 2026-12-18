"""A constant-capacity support forecast teacher for PPO. Labels are training-only."""

import inspect
from p07.common import check


def targets(lab, done, n, multi):
    """20 / 100 / 220 ms endpoints relative to the sampled action.
    Censor targets outside this rollout and after a reset, also for the instantaneous control.
    """
    import torch

    x = lab.reshape(-1, n, 6)
    ended = done.reshape(-1, n).long()
    episode = ended.cumsum(0) - ended
    t = torch.arange(len(x), device=lab.device)
    out = []
    masks = []
    for k in (0, 4, 10):
        j = (t + k).clamp(max=len(x) - 1)
        ok = (episode[j] == episode) & ((t + k < len(x))[:, None])
        out.append((x[j] if multi else x) * ok[..., None])
        masks.append(ok.float())
    return torch.cat([*out, torch.stack(masks, -1)], -1).reshape(-1, 21).contiguous()


def loss(aux, trunk, obs, actions, labels, use_action):
    import torch

    action = actions.tanh()
    if not use_action:
        action = torch.zeros_like(action)
    y = aux(torch.cat([trunk(obs), action], 1))
    errors = (y - labels[:, :18]).view(-1, 3, 6).square().mean(-1)
    w = labels[:, 18:]
    return (w * errors).sum() / w.sum().clamp_min(1)


def phase_advantage(adv, stop, restart, brake_weight, restart_weight):
    if not brake_weight and not restart_weight:
        return adv
    weight = 1.0 + brake_weight * stop.float() + 2.0 * restart_weight * restart.float()
    return adv * (weight / weight.mean())


def edit_supervision(src):
    # Compiled path arrives after V3 has checked the unmodified source and minibatch digest.
    edits = [
        (
            "mode='train' if updates==UPDATES else 'probe'",
            "mode='train' if updates in (512,1024) else 'probe'",
        ),
        ("nn.Linear(96,6)", "nn.Linear(96,18)"),
        ("labels=torch.cat(targets)", "labels=_p13_targets(torch.cat(targets),done,N,_multi)"),
        (
            "prediction=aux(torch.cat([trunk(obs),a[ids].tanh()],1))",
            "prediction=_p13_loss(aux,trunk,obs,a[ids],labels[ids],_condition)",
        ),
        ("prediction_loss=(prediction-labels[ids]).square().mean()", "prediction_loss=prediction"),
    ]
    line = "adv = (adv-adv.mean())/(adv.std()+1e-8)"
    edits.append((line, line + "\n            adv = _credit(adv,stop,restart_mask,_halt,_restart)"))
    for old, new in edits:
        check(src.count(old) == 1, "unrecognized lane edit " + old)
        src = src.replace(old, new)
    return src


def solo(fn):
    import hashlib
    from p08 import v2_graph

    src = inspect.getsource(fn)
    check(
        hashlib.sha256(src.encode()).hexdigest() == v2_graph.PINS[("p08.fast_vector", "_lane")],
        "solo lane mismatch",
    )
    ns = dict(fn.__globals__)
    exec(compile(edit_supervision(src), "<P13-eager>", "exec"), ns)
    return ns["_lane"]


def extra(arm):
    return dict(
        _credit=phase_advantage,
        _halt="_halt_" in arm or "_both_" in arm,
        _restart="_restart_" in arm or "_both_" in arm,
        _p13_targets=targets,
        _p13_loss=loss,
        _multi=arm.endswith("multi"),
        _condition="_act_" in arm,
    )
