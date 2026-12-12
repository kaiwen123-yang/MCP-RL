"""Offline teacher and fast student for causal four-foot force estimation.

Decision k receives rows k-65..k-1, oldest first. A row consists of
q12, dq12, position target active before that row, and body gyro3.
pd is the four-foot analytic estimate at the same one-tick delay.
Both models estimate force residuals; neither receives force labels.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

HISTORY = 65
_WIDTH = 448
_HEADS = 7
# Each entry is the number of completed 500 Hz samples in one leg token.
_PATCHES = (16, 16, 16, 4, 4, 4, 2, 1, 1, 1)


def _position():
    # Lag of the final sample in each token in ticks. Fine bins end at -3,-2,-1.
    ends = torch.tensor(_PATCHES, dtype=torch.float32).cumsum(0) - (HISTORY + 1)
    rates = torch.exp(torch.arange(0, _WIDTH, 2, dtype=torch.float32)
                      * (-math.log(10000.) / _WIDTH))
    phase = ends[:, None] * rates[None, :]
    return .2 * torch.stack((phase.sin(), phase.cos()), -1).reshape(1, 1, 10, _WIDTH)


class _Attention(nn.Module):
    """Attention along time with a causal mask, or across legs at a single time."""
    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal
        self.ln1 = nn.LayerNorm(_WIDTH)
        self.qkv = nn.Linear(_WIDTH, 3 * _WIDTH)
        self.out = nn.Linear(_WIDTH, _WIDTH)
        self.ln2 = nn.LayerNorm(_WIDTH)
        self.ff = nn.Sequential(nn.Linear(_WIDTH, 3 * _WIDTH),
                                nn.GELU(approximate='tanh'),
                                nn.Linear(3 * _WIDTH, _WIDTH))

    def forward(self, h):
        # Interface always [batch, leg, end time, width].
        if not self.temporal:
            h = h.transpose(1, 2)
        b, groups, n, c = h.shape
        x = h.reshape(b * groups, n, c)
        z = self.qkv(self.ln1(x)).view(b * groups, n, 3, _HEADS, c // _HEADS)
        q, k, v = z.permute(2, 0, 3, 1, 4).unbind(0)
        v = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=self.temporal)
        x = x + self.out(v.transpose(1, 2).reshape(b * groups, n, c))
        x = x + self.ff(self.ln2(x))
        x = x.reshape(b, groups, n, c)
        return x if self.temporal else x.transpose(1, 2)


class _Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.slow = nn.Linear(16 * 12, _WIDTH)
        self.mid = nn.Linear(4 * 12, _WIDTH)
        self.pair = nn.Linear(2 * 12, _WIDTH)
        self.fast = nn.Linear(2 * 12, _WIDTH)
        self.leg_code = nn.Parameter(torch.empty(1, 4, 1, _WIDTH))
        nn.init.normal_(self.leg_code, std=.08)
        self.register_buffer('position', _position(), persistent=False)
        self.layers = nn.ModuleList(_Attention(axis == 'T') for axis in 'TTSTTSTS')
        self.norm = nn.LayerNorm(_WIDTH)

    def tokens(self, x):
        b = x.size(0)
        # Preserve FL, FR, RL, RR order and the three joints of each leg.
        joints = x[:, :, :36].reshape(b, HISTORY, 3, 4, 3).permute(0, 3, 1, 2, 4)
        gyro = x[:, None, :, 36:].expand(-1, 4, -1, -1)
        a = torch.cat((joints.reshape(b, 4, HISTORY, 9), gyro), -1)
        # Concatenation in time retains every sample. Never average an impact away.
        z0 = self.slow(a[:, :, :48].reshape(b, 4, 3, 192))
        z1 = self.mid(a[:, :, 48:60].reshape(b, 4, 3, 48))
        z2 = self.pair(a[:, :, 60:62].reshape(b, 4, 1, 24))
        recent = a[:, :, 62:]
        z3 = self.fast(torch.cat((recent, recent - a[:, :, 61:64]), -1))
        h = torch.cat((z0, z1, z2, z3), dim=2)
        return h + self.leg_code.to(h.dtype) + self.position.to(h.dtype)

    def forward(self, x):
        h = self.tokens(x)
        for i, layer in enumerate(self.layers):
            if i == 7:
                # The final spatial block only mixes the four most recent tokens.
                h = h[:, :, -1:]
            h = layer(h)
        return self.norm(h[:, :, 0].float())


class MediumForce(nn.Module):
    """Return nonnegative ordered P10/P50/P90 (N) and contact/load logits.

    The student uses three dense operations over the same 65-tick history.
    With or without distillation it has exactly the same inference graph.
    """
    def __init__(self, kind):
        super().__init__()
        if kind not in ('teacher', 'student'):
            raise ValueError("kind must be 'teacher' or 'student'")
        self.kind = kind
        self.register_buffer('mean', torch.zeros(39))
        self.register_buffer('scale', torch.ones(39))
        if kind == 'teacher':
            self.encoder = _Teacher()
            self.readout = nn.Linear(_WIDTH, 5)
            nn.init.normal_(self.readout.weight, std=.006)
            nn.init.zeros_(self.readout.bias)
        else:
            # One contiguous chronological input, no Python loop over legs or time.
            self.encoder = nn.Sequential(nn.Flatten(1), nn.Linear(HISTORY * 39, 160),
                                         nn.GELU(approximate='tanh'), nn.Linear(160, 96),
                                         nn.GELU(approximate='tanh'))
            self.readout = nn.Linear(96, 20)

    def forward(self, obs, pd):
        if not torch.jit.is_tracing():
            if obs.ndim != 3 or obs.shape[1:] != (HISTORY, 39):
                raise ValueError('obs must have shape [B,65,39]')
            if pd.shape != (obs.size(0), 4):
                raise ValueError('pd must have shape [B,4]')
        x = ((obs.float() - self.mean.float()) / self.scale.float().clamp_min(1.e-4)).clamp(-8., 8.)
        h = self.encoder(x)
        with torch.autocast(device_type=obs.device.type, enabled=False):
            z = self.readout(h.float()).reshape(obs.size(0), 4, 5)
            median = 3. * F.softplus((pd.float() + 35. * z[:, :, 0]) / 3.)
            lo = (median - 12. * F.softplus(z[:, :, 1])).clamp_min(0.)
            hi = median + 12. * F.softplus(z[:, :, 2])
            return torch.stack((lo, median, hi), -1), z[:, :, 3:].contiguous()
