"""Audit a 3 x 3 p02x.mpm sweep. ok means readable and complete. passed is M1."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


GRID = {(d, w) for d in (4, 2, 1) for w in (6, 10, 16)}
LIMIT = 0.05


def require(value, label):
    if not value:
        raise ValueError(label)


def summary(row):
    d, w = key = row['dx_mm'], row['width_d']
    require(key in GRID and row['ok'] is True, f'invalid run {key}')
    cols = w * 44 // d
    ppc = row['points_per_cell']
    require(ppc in (1, 8), 'invalid particle count')
    expect = dict(schema='p02x-dp-probe-v1', diameter_mm=44, depth_d=2,
                  density_kg_m3=2200., young_Pa=353700., poisson=.3, phi_deg=30,
                  points=ppc*cols**2*(88//d), nodes=(cols+7)**2*(132//d+7),
                  substeps=24000//d, dp_projection_checks=3, wait_s=.04, stroke_s=.08,
                  clearance_m=.008, max_penetration_relative_to_initial_plane_m=.008,
                  bin_width_s=.0008)
    for name, x in expect.items():
        require(row[name] == x, f'{key} {name} mismatch')
    require(math.isclose(row['dt_s'], d * 1.e-5, rel_tol=1e-10), 'time step mismatch')
    require(0 <= row['mass_rel_error'] < 1e-5 and 0 <= row['gravity_impulse_rel_error'] < 5e-4
            and 0 < row['cfl'] < .35, f'{key} numerical checks')
    arrays = {}
    for name in ('peak_N', 'raw_peak_N', 'impulse_Ns', 'pause_force_max_N', 'curve_N'):
        values = np.asarray(row[name], dtype=float)
        target = (2, 100) if name == 'curve_N' else (2,)
        require(values.shape == target and np.isfinite(values).all(), f'{key} {name}')
        arrays[name] = values
    curve = arrays['curve_N']
    require(np.allclose(curve.max(axis=1), arrays['peak_N'], atol=1e-10, rtol=1e-8)
            and np.allclose(curve.sum(axis=1)*row['bin_width_s'], arrays['impulse_Ns'],
                            atol=1e-10, rtol=1e-8)
            and np.all(arrays['raw_peak_N'] >= arrays['peak_N']-1.e-10), f'{key} curve checksum')
    loaded = (np.all(arrays['impulse_Ns'] > 1e-5)
              and np.all((arrays['pause_force_max_N'] >= 0) & (arrays['pause_force_max_N'] < 1e-5)))
    require(row['loaded'] is bool(loaded), f'{key} loaded flag')
    return key, arrays


def errors(row, ref):
    out = {}
    for field in ('curve_N', 'peak_N', 'raw_peak_N', 'impulse_Ns'):
        x, y = row[field], ref[field]
        a, b = abs(x-y), abs(y)
        if a.ndim == 2:
            a, b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        out[field] = [float(i/j) if j > 0. else None for i, j in zip(a, b)]
    return out


def audit(rows):
    require(len(rows) == 9, 'need nine different dx,width receipts')
    digest = hashlib.sha256(Path(__file__).with_name('mpm.py').read_bytes()).hexdigest()
    keys = ['device', 'warp_version', 'source_sha256', 'points_per_cell']
    settings = {k: rows[0][k] for k in keys}
    require(settings['source_sha256'] == digest, 'mpm.py version mismatch')
    samples = {}
    unloaded = []
    for row in rows:
        require(all(row[k] == settings[k] for k in keys), 'mixed implementations')
        key, arrays = summary(row)
        require(key not in samples, f'duplicate receipt {key}')
        samples[key] = arrays
        if not row['loaded']:
            unloaded.append(key)
    require(set(samples) == GRID, 'incomplete panel')
    comparisons = []
    for x, y in [((2,w), (1,w)) for w in (10,16)] + [((d,10), (d,16)) for d in (2,1)]:
        diff = errors(samples[x], samples[y])
        good = all(t is not None and t <= LIMIT for pair in diff.values() for t in pair)
        comparisons.append(dict(a_dx_width=x, ref_dx_width=y, relative_errors=diff, passed=good))
    return dict(ok=True, passed=not unloaded and all(c['passed'] for c in comparisons),
                threshold=LIMIT, comparisons=comparisons, unloaded=unloaded, **settings,
                scope='M1 numerical convergence for the frozen 44 mm smooth probe only')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args()
    try:
        result = audit([json.loads(p.read_text(encoding='utf-8').strip().splitlines()[-1])
                        for p in args.files])
    except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError) as exc:
        print(json.dumps(dict(ok=False, passed=False, error=str(exc))))
        raise SystemExit(2)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
