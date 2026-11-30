"""W62 mixed event policy and independently checkpointed random streams."""
import json
from pathlib import Path

import torch
from torch import nn

from s1_w59_model_fields import NS

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "experiments/terrain_memory/w62/learning/e62-study.json"
SPEC = json.loads(CONFIG.read_text())
STUDY = SPEC["id"]
RESULT = ROOT / "results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning" / STUDY
RUN = ROOT / "work/w62/learning" / STUDY
SIGMA = SPEC["normal_std_in_raw_coordinates"]
ROLES = ("initial", "explore-A", "explore-B", "actor", "critic")


def rng(seed, role, state=None):
    # Ten disjoint low-32-bit slots per seed. Torch CPU can alias seeds that differ only in high bits.
    g = torch.Generator(device="cpu").manual_seed(6200000 + 10 * int(seed) + ROLES.index(role))
    if state is not None:
        g.set_state(state)
    return g


def network(inputs, outputs):
    layers = nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64,64), nn.Tanh(), nn.Linear(64,outputs))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class MixedPolicy(nn.Module):
    def __init__(self, active, prior):
        super().__init__()
        self.register_buffer("active", torch.as_tensor(active, dtype=torch.float32))
        self.modes, self.dims = self.active.shape
        self.inputs = NS + 3 + 2 * self.modes + 1
        self.net = network(self.inputs,self.modes*(1+self.dims))
        with torch.no_grad():
            self.net[-1].bias[:self.modes].copy_(torch.as_tensor(prior).log())

    def forward(self, obs):
        out = self.net(obs.asinh())
        lp = out[..., :self.modes].masked_fill(obs[..., -self.modes:] < .5, -1.e9).log_softmax(-1)
        mu = out[..., self.modes:].reshape(*out.shape[:-1], self.modes, self.dims)
        return lp, mu

    def logp(self, lp, mu, mode, raw):
        import math
        row = torch.arange(len(mode))
        normal = -.5*((raw-mu[row,mode])/SIGMA).square() - math.log(SIGMA*math.sqrt(2*math.pi))
        return lp[row,mode] + (normal*self.active[mode]).sum(-1)

    def kl(self, oldlp, oldmu, lp, mu):
        gaussian = .5*(((mu-oldmu)/SIGMA).square()*self.active).sum(-1)
        return (oldlp.exp()*(oldlp-lp+gaussian)).sum(-1).mean()


class Critic(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.net = network(inputs,1)

    def forward(self, obs):
        return self.net(obs.asinh()).squeeze(-1)


def heads(seed, active, prior):
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng(seed, "initial").get_state())
        actor = MixedPolicy(active,prior)
        return actor, Critic(actor.inputs)

