"""S7 offline forecaster. Each query is evaluated independently given shared
telemetry. The order law uses 2 ms blocks with sub-block labels from 5 kHz
records. No future command, true terrain, trial index or measured force input.
"""
import torch
from torch import nn
from torch.nn import functional as F
from p06.timed import Fusion

TICKS = 225
MODES = 4
WIDTH = 192
RISK_N = 180.
ARMS = ('plain', 'role', 'action', 'joint')


class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.proj = nn.Linear(WIDTH, 3*WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH*2),
                                nn.SiLU(), nn.Linear(2*WIDTH, WIDTH))

    def forward(self, x):
        n, l, _ = x.shape
        q, k, v = self.proj(self.norm(x)).reshape(n, l, 3, 6, WIDTH//6).permute(2, 0, 3, 1, 4).unbind()
        z = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(z.transpose(1, 2).reshape(n, l, WIDTH))
        return x + self.ff(x)


class Forecast(nn.Module):
    """2 x 2: explicit current support roles and planned-action conditioning.

    The clock of the first valid pair and the chance of an old-foot peak are
    decoded conditionally on a common latent scenario. Components are not
    observed classes. There is no ground-truth future teacher forcing.
    """
    def __init__(self, arm, n_action):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.role_on = arm in ('role', 'joint')
        self.action_on = arm in ('action', 'joint')
        self.history = Fusion('age')
        self.history.requires_grad_(False)
        for layer in self.history.blocks[-4:]:
            layer.requires_grad_(True)
        self.history.final.requires_grad_(True)
        self.register_buffer('centre', torch.zeros(n_action))
        self.register_buffer('scale', torch.ones(n_action))
        self.foot = nn.Linear(769, WIDTH)
        self.roles = nn.Sequential(nn.Linear(4, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.body = nn.Linear(768 + 4, WIDTH)
        self.plan = nn.Sequential(nn.Linear(n_action + 1, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.interact = nn.Sequential(Interaction(), Interaction())
        self.norm = nn.LayerNorm(WIDTH)
        self.mix = nn.Linear(WIDTH, MODES)
        self.slot = nn.Linear(WIDTH, MODES*WIDTH)
        self.time = nn.Parameter(torch.randn(TICKS, 64)*.02)
        self.condition = nn.Linear(WIDTH, 128)
        # 0-20 continuous count bins, 21 = formal first confirmation during
        # this block. Two conditional exceedance hazards and the force path.
        self.path = nn.Sequential(nn.Linear(64, 80), nn.SiLU(), nn.Linear(80, 33))
        self.marks = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 6))
        with torch.no_grad():
            self.path[-1].bias[21:24].copy_(torch.tensor([-2., -6., -6.]))
            self.path[-1].bias[24] = .45

    def encode(self, x):
        # x: received 65x39 telemetry, plus age in 20 ms units and repeat flag.
        return self.history.encode(x)

    def query(self, history, pd, role, action, offset):
        # history may be expanded over an arbitrary list of candidate plans.
        # Only the last received analytical prior is used.
        f = (pd.float()/100.).clamp(-3, 3)
        leg = self.foot(torch.cat((history, f.unsqueeze(-1)), -1))
        r = role.float()
        paired = torch.stack((r, 1.-r, r*f, (1.-r)*f), -1)
        leg = leg + float(self.role_on)*self.roles(paired)
        body = self.body(torch.cat((history.mean(1), f), -1))
        a = ((action-self.centre)/self.scale).clamp(-6., 6.) * float(self.action_on)
        token = self.plan(torch.cat((a, offset[:, None].float()/150.), -1))
        tokens = torch.cat((leg, body[:, None], token[:, None]), 1)
        c = self.norm(self.interact(tokens)[:, -1])
        logw = self.mix(c).float().log_softmax(-1)
        h = self.slot(c).view(-1, MODES, WIDTH)
        gain, bias = self.condition(h).chunk(2, -1)
        features = self.time[None, None]*(1.+gain[:, :, None])+bias[:, :, None]
        raw = self.path(features).float()
        # The load-run head defines the event distribution, not a second
        # time regressor independent of support. Counts reset on unloading.
        logrun = raw[..., :22].log_softmax(-1)
        log_hit = logrun[..., 21]
        log_wait = F.logsigmoid(torch.logsumexp(raw[..., :21], -1)-raw[..., 21])
        # In a block WITH confirmation, count an exceedance strictly before
        # the exact 5 kHz confirmation only. Other blocks use a full 2 ms.
        risk = raw[..., 22:24]
        # Soft contact during fitting. A hard airborne mask is available at
        # inference. A 2 ms mean cannot recover a 0.2 ms peak, so predict
        # pre-confirmation peak and impulse as separate raw-resolution marks.
        contact = raw[..., 29:33]
        total = F.softplus(raw[..., 24:25])*160.
        shares = (raw[..., 25:29]+F.logsigmoid(contact)).softmax(-1)
        force = shares*total
        z = self.marks(h).float().view(-1, MODES, 2, 3)
        mid = F.softplus(z[..., 0])
        levels = torch.stack((mid*z[..., 1].sigmoid(), mid, mid+F.softplus(z[..., 2])), -1)
        return dict(logw=logw, logrun=logrun, hit=log_hit, wait=log_wait,
                    risk=risk, force=force, contact=contact, levels=levels)

    def forward(self, x, pd, role, action, offset):
        return self.query(self.encode(x), pd, role, action, offset)


def gather_t(x, tick):
    # Tick is a count (1..TICKS). x is B x mode x tick.
    return x.gather(-1, (tick-1)[:, None, None].expand(-1, x.shape[1], 1)).squeeze(-1)


def exclusive(log_no):
    return F.pad(log_no.cumsum(-1)[..., :-1], (1, 0))


def laws(y):
    """Marginalize random stopping time under each latent scenario, exactly.

    U_t is joint survival of both events through t-1 (old risk and
    confirmation). At t the first old exceedance can occur with no new
    confirmation, or in the same block before confirmation. Integrating both
    over t gives P(old exceedance before confirmation, by t). The separate
    confirmation law does not terminate after an old exceedance.
    """
    no, hit = y['wait'], y['hit']
    prior_no = exclusive(no)
    no_old = F.logsigmoid(-y['risk'][..., 0])
    prior_old = exclusive(no_old)
    old_first = torch.logaddexp(no+F.logsigmoid(y['risk'][..., 0]),
                                hit+F.logsigmoid(y['risk'][..., 1]))
    logw = y['logw'][:, :, None]
    confirmation = (logw+prior_no+hit).exp().sum(1)
    first = (logw+prior_no+prior_old+old_first).exp().sum(1)
    return confirmation, first


def marks_loss(pred, value):
    e = value[:, None, :, None]-pred
    quant = pred.new_tensor([.1, .5, .9])
    return torch.maximum(e*quant, e*(quant-1)).mean((-1, -2))


def objective(y, d):
    """Right-censored joint event likelihood and supervised path/mark losses."""
    hit, wait, risk = y['hit'], y['wait'], y['risk']
    valid = d['valid']
    confirmed = d['confirmed']
    end = d['end']
    index = torch.arange(1, TICKS+1, device=hit.device)
    reached = index[None, :] <= valid[:, None]
    prior = index[None, :] < end[:, None]
    early = d['early']
    first = d['first']
    # Conditional path likelihood, including S(t_observed) if censored.
    at = confirmed[:, None]
    log_time = gather_t(exclusive(wait), end) + torch.where(at, gather_t(hit, end), gather_t(wait, end))
    # If both events lie in the last 2 ms, use the strict-order channel.
    before = torch.where(early, first, end)
    r0 = risk[..., 0]
    last = torch.where(((before == end) & confirmed)[:, None],
                       gather_t(risk[..., 1], before), gather_t(r0, before))
    log_old = gather_t(exclusive(F.logsigmoid(-r0)), before)
    log_old = log_old + F.logsigmoid(torch.where(early[:, None], last, -last))
    lk = y['logw'] + log_time + log_old
    nll = -torch.logsumexp(lk, 1).mean()
    post = lk.detach().softmax(1)
    # Auxiliary supervision on the pre-confirmation measured count bins.
    code = d['run'].long().clamp_min(0).add(9).div(10, rounding_mode='floor').clamp_max(20)
    lab = code[:, None, :, None].expand(-1, MODES, -1, 1)
    lp = y['logrun'].gather(-1, lab).squeeze(-1) - wait
    m = (reached & prior).float()
    run_loss = -((lp*post[..., None]).sum(1)*m).sum()/m.sum().clamp_min(1.)
    curve = d['curve'].clamp_min(0.)
    f = ((y['force']-curve[:, None])/80.).abs().mean(-1)
    contact = F.binary_cross_entropy_with_logits(
        y['contact'], (curve[:, None]>1.).float().expand_as(y['contact']), reduction='none').mean(-1)
    fm = reached.float()
    curve_loss = (((f+.35*contact)*post[..., None]).sum(1)*fm).sum()/fm.sum().clamp_min(1.)
    ok = d['mark_ok'].float()
    mark_loss = ((marks_loss(y['levels'], d['marks'])*post).sum(1)*ok).sum()/ok.sum().clamp_min(1.)
    # The forecast score is at a fixed publicly known horizon. Do not label
    # truncated observations without an observed event as negatives.
    pc, pr = laws(y)
    t = d['horizon']
    qc = pc.cumsum(-1).gather(1, (t-1)[:, None]).squeeze(1)
    qr = pr.cumsum(-1).gather(1, (t-1)[:, None]).squeeze(1)
    wc = d['full'].float()
    wr = (d['full'] | early).float()
    brier = ((qc-confirmed.float()).square()*wc).sum()/wc.sum().clamp_min(1.)
    brier = brier+((qr-early.float()).square()*wr).sum()/wr.sum().clamp_min(1.)
    loss = nll+.18*run_loss+1.5*curve_loss+2.*mark_loss+.5*brier
    return loss, torch.stack([loss, nll, run_loss, curve_loss, mark_loss, brier]).detach()


def forecast(y, horizon):
    """Forecast without true future inputs, normalized probability mass by horizon."""
    pc, pr = laws(y)
    t = torch.arange(1, TICKS+1, device=pc.device)
    valid = t[None, :] <= horizon[:, None]
    w = y['logw'].exp()
    pc = pc*valid
    pr = pr*valid
    p = pc.sum(1)
    force = y['force']*(y['contact']>0.)
    # Enforce zero loads on inferred airborne feet, redistribute the total
    # only among the remaining feet, zero all loads on flight.
    force = force/force.sum(-1, keepdim=True).clamp_min(1.e-8)*y['force'].sum(-1, keepdim=True)
    # Diagnostic: independently redraw the latent risk scenario, preserving
    # the time marginal and strict ordering rule within the last block.
    # This is a coupling check, not a separately trained independent model.
    no_old = F.logsigmoid(-y['risk'][..., 0])
    until_hit = exclusive(no_old) + F.logsigmoid(-y['risk'][..., 1])
    at_hit = (-until_hit.expm1()*w[..., None]).sum(1)
    timeout = -(gather_t(no_old.cumsum(-1), horizon).expm1()*w).sum(1)
    redraw = (pc*at_hit).sum(1) + (1.-p)*timeout
    return dict(p_confirm=p, p_risk=pr.sum(1), p_risk_redraw=redraw, confirm_cdf=pc.cumsum(1),
                risk_cdf=pr.cumsum(1), time_ms=(pc*t*2.).sum(1)/p.clamp_min(1.e-12),
                levels=(y['levels']*w[:, :, None, None]).sum(1),
                force=(force*w[:, :, None, None]).sum(1), mode=w)
