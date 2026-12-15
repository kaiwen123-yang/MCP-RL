"""Development factorial. Treatment-independent worlds and immutable positions."""
from itertools import product
import hashlib
import json
import numpy as np
from p04 import xdr_plan

SEED = 7121411
CARDS = dict(short_brake=250, hidden_hold=750)
# First unmasked is the fixed reference. Twin is excluded from every effect.
GRID = dict(base=(1, False), masked=(1, True), late=(5, False), both=(5, True))
TWINS = (112, 113, 114, 115)
JOBS = {'grid': (4, list(range(112, 128))), 'feedback': (1, list(range(128,136)))}


def key(line, i):
    return f'P04-dev-J7-{line}-{i:02d}'


def arms(line, i):
    if line == 'grid':
        return list(GRID) + (['twin'] if i in TWINS else [])
    if line == 'feedback':
        return ['one','two','base']
    raise ValueError(line)


def spec(line, i):
    assert i in JOBS[line][1]
    # Cross the four route/entry cells with the 2x2 load/friction design.
    j = i - JOBS[line][1][0]
    block, cell = divmod(j, 4)
    reverse, soft = divmod(cell, 2)
    loaded = (block & 1) ^ soft
    low = (block >> 1) ^ reverse
    if line == 'feedback':
        low = block ^ reverse
    side = 1 - 2 * ((block ^ reverse ^ soft) & 1)
    rng = np.random.default_rng([SEED, i])
    mu = float(rng.uniform(.34, .385)) if low else .5
    mass = float(rng.uniform(.55, .74)) if loaded else 0.
    lever = [.06, side*.075, .03] if loaded else [0.]*3
    sample = 71214000 + i
    cfg = xdr_plan.get(0)
    for field in ('panel_sha256', 'generator_sha256'):
        cfg.pop(field)
    d = cfg['domain']
    d.update(id=key(line, i), parent=i, source_group=f'J7-{line}-{i}', case='A',
             tier=f'load{loaded}-lowmu{low}', route='reverse' if reverse else 'forward',
             medium='all_patch' if soft else 'rigid', yaw_rad=side*float(rng.uniform(.002,.027)),
             vy_m_s=-side*float(rng.uniform(.003,.012)), hard_mu=mu, soft_mu=mu,
             load_kg=mass, load_offset_body_m=lever, specimen=sample,
             material_log_multipliers=xdr_plan._material(sample).tolist(), material_source='fresh_TM02',
             random_key=[SEED,i], batch=block+1, quartet=block+1, reserved_combination=False, levels={})
    for k in ('medium','route','specimen','load_kg','load_offset_body_m','case','parent'):
        cfg[k] = d[k]
    names = arms(line, i)
    batches = [(a, list(CARDS)) for a in names if a != 'twin']
    if line == 'feedback':
        batches = [(a,[card]) for card in CARDS for a in names]
    if 'twin' in names:
        batches.insert(1, ('twin', ['short_brake']))
    cfg.update(group='J7', protocol='P04-dev-J7-'+line, stage=line, arms=names, seed=SEED,
               cards=CARDS, batches=batches, planned=sum(len(b) for _,b in batches),
               policy_seed=6201, model_seed=7661, method='both-7661',
               authorization='J6 strict pre-write, B0, true contact gate and nominal hardware bounds')
    return cfg


def manifest(line):
    width, order = JOBS[line]
    rows = [spec(line, i) for i in order]
    if line == 'grid':
        assert len({(r['route'], r['medium'], r['domain']['tier']) for r in rows}) == 16
        assert sum(r['planned'] for r in rows) == 132
    if line == 'feedback':
        from .candidates import LIBRARY
        assert sum(r['planned'] for r in rows) == 48
        return dict(lanes=width, seed=SEED, order=order, jobs=rows, library=LIBRARY,
                    resources=[1,5,0,5], simulation_only=True)
    return dict(lanes=width, seed=SEED, order=order, jobs=rows, grid=GRID, twins=TWINS,
                resources=[1,6,0,5], simulation_only=True)


def digest(line):
    return hashlib.sha256(json.dumps(manifest(line), sort_keys=True, separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


if __name__ == '__main__':
    for line in JOBS:
        print(line, digest(line))
