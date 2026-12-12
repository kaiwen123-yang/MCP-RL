"""Causal Go2 force estimators. The final observation is one tick before the readout.

obs[:, i] is chronological: q[12], dq[12], target_applied_before_q[12], gyro[3].
Callers align the target and supply only completed samples, oldest first.
pd is the equally delayed, four-leg analytic estimate in N.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

HISTORY = {'temporal9': 9, 'temporal33': 33, 'leg33': 33, 'leg33res': 33}
_WIDTH = 192
_HEADS = 6
_DEPTH = 4


def _lag_code(length, stride):
    # Signed lag in 2 ms ticks at token completion, ending at -1. For the
    # three-frame patch the within-patch order is encoded by the input projection.
    lag = -(1 + stride * torch.arange(length - 1, -1, -1, dtype=torch.float32))
    freq = torch.exp(torch.arange(0, _WIDTH, 2, dtype=torch.float32) *
                     (-math.log(10000.) / _WIDTH))
    phase = lag[:, None] * freq[None, :]
    return .2 * torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(1, length, _WIDTH)


class _Block(nn.Module):
    def __init__(self, causal):
        super().__init__()
        self.causal = causal
        self.norm1 = nn.LayerNorm(_WIDTH)
        self.qkv = nn.Linear(_WIDTH, 3 * _WIDTH)
        self.out = nn.Linear(_WIDTH, _WIDTH)
        self.norm2 = nn.LayerNorm(_WIDTH)
        self.ff = nn.Sequential(nn.Linear(_WIDTH, 3 * _WIDTH),
                                nn.GELU(approximate='tanh'),
                                nn.Linear(3 * _WIDTH, _WIDTH))

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, _HEADS, c // _HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=self.causal)
        x = x + self.out(z.transpose(1, 2).reshape(b, n, c))
        return x + self.ff(self.norm2(x))


class ForceTransformer(nn.Module):
    """Four pre-norm blocks, approximately 1.49M parameters in every arm.

    Temporal models have 9/33 causal tokens containing all legs. Leg models
    use 11 nonoverlapping chronological patches per leg in three shared
    causal blocks. The fourth block exchanges information among four tokens
    with identical timestamps. No spatial attention sees a later frame.
    """
    def __init__(self, method):
        super().__init__()
        if method not in HISTORY:
            raise ValueError(f'Unknown force estimator {method!r}')
        self.method = method
        self.history = HISTORY[method]
        self.legwise = method in ('leg33', 'leg33res')
        self.register_buffer('mean', torch.zeros(39))
        self.register_buffer('scale', torch.ones(39))
        stride = 3 if self.legwise else 1
        self.register_buffer('position', _lag_code(self.history // stride, stride),
                             persistent=False)
        self.embed = nn.Linear(36 if self.legwise else 39, _WIDTH)
        if self.legwise:
            # FL, FR, RL, RR. The embedding is an anatomical index only.
            self.leg_code = nn.Parameter(torch.empty(1, 4, 1, _WIDTH))
            nn.init.normal_(self.leg_code, std=.08)
        self.blocks = nn.ModuleList(_Block(causal=not (self.legwise and i == _DEPTH-1))
                                    for i in range(_DEPTH))
        self.norm = nn.LayerNorm(_WIDTH)
        self.readout = nn.Linear(_WIDTH, 5 if self.legwise else 20)

    def _encode(self, x):
        b, t, _ = x.shape
        if self.legwise:
            # [B,T,3 groups of 4 legs,3 joints] -> [B,4,T,9].
            legs = x[:, :, :36].reshape(b, t, 3, 4, 3).permute(0, 3, 1, 2, 4)
            gyro = x[:, None, :, 36:].expand(-1, 4, -1, -1)
            patch = torch.cat((legs.reshape(b, 4, t, 9), gyro), -1)
            h = self.embed(patch.reshape(b, 4, 11, 36))
            h = h + self.position.to(h.dtype) + self.leg_code.to(h.dtype)
            h = h.reshape(b * 4, 11, _WIDTH)
        else:
            h = self.embed(x)
            h = h + self.position.to(h.dtype)
        for j, block in enumerate(self.blocks):
            if self.legwise and j == _DEPTH - 1:
                # Retain just the newest completed patch from each leg.
                h = h[:, -1].reshape(b, 4, _WIDTH)
            h = block(h)
        return h if self.legwise else h[:, -1]

    def forward(self, obs, pd):
        if obs.ndim != 3 or obs.shape[1:] != (self.history, 39):
            raise ValueError(f'{self.method} expects [B,{self.history},39]')
        if pd.shape != (obs.shape[0], 4):
            raise ValueError('pd must be [B,4]')
        # Keep normalization and all force-scale arithmetic out of low precision.
        x = ((obs.float() - self.mean.float()) / self.scale.float().clamp_min(1.e-4)).clamp(-8., 8.)
        h = self._encode(x)
        with torch.autocast(device_type=obs.device.type, enabled=False):
            z = self.readout(self.norm(h.float())).reshape(obs.shape[0], 4, 5)
            offset = pd.float() if self.method == 'leg33res' else 30.
            center = 3. * F.softplus((offset + 35. * z[:, :, 0]) / 3.)
            lo = (center - 12. * F.softplus(z[:, :, 1])).clamp_min(0.)
            hi = center + 12. * F.softplus(z[:, :, 2])
            return torch.stack((lo, center, hi), -1), z[:, :, 3:].contiguous()
