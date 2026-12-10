"""Kinematic screen of the recorded early RR swing opportunities. Never drives the controller.
A clear planned square in this frozen-pose screen does not establish controller feasibility.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation
from w63.revisit_native_audit import read, tick, load, overlap, SOLE, ROOT, OLD

SPEC = read(ROOT/'experiments/terrain_memory/w62/motion/b0.json')
R = np.asarray(SPEC['transfer_radius'][:2])
HALF = np.sqrt(SOLE)/2
CELL = SPEC['cell_width_m']


def frame(control, swing):
    rows = control[tick(control[:, 0]) == tick(swing['time_s'])]
    if len(rows) != 1:
        raise ValueError('Missing pre-swing rotation')
    x, y = Rotation.from_quat(rows[0, [5, 6, 7, 4]]).as_matrix()[:2, 0]
    return np.array([[x, -y], [y, x]])/np.hypot(x, y)


def screen(swing, ctl, s):
    frame_xy = frame(ctl, swing)
    center = np.asarray(swing['nominal'][:2])
    target = s['pre_action_public']['target']
    rects = np.asarray(target['rectangles'])
    lower = CELL*np.asarray(s['treated_cell_keys'])
    treated = np.c_[lower, lower+CELL]
    pad = np.abs(frame_xy)@R
    # Every possible center is inside this axis-aligned enclosure. A separated
    # interval on either axis proves non-intersection, not the converse.
    low, high = center-pad-HALF, center+pad+HALF
    separated = np.all(np.any((low >= rects[:, 2:]) | (high <= rects[:, :2]), axis=1))
    # Body-frame lateral action is positive to the right for RR.
    actions = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]) * R
    points = center + (actions * [1, -1]) @ frame_xy.T
    area = overlap(points, rects)/SOLE
    grid = overlap(points, treated)/SOLE
    # Signed L-infinity separation from the closest expanded treated cell.
    clearance = np.max(np.maximum(lower-points[:, None, :],
                         points[:, None, :]-lower-CELL), axis=2).min(axis=1)-HALF
    best = int(np.argmax(clearance))
    recorded = np.asarray(swing['landing'][:2])
    delta = frame_xy.T@(recorded-center)
    if np.any(np.abs(delta) > R+1e-6):
        raise ValueError('Recorded displacement exceeds recorded B0 range')
    return dict(whole_box_cannot_overlap=bool(separated), tick=int(tick(swing['time_s'])),
                nominal_distance_mm=float(1000*np.linalg.norm(center-target['xy'])),
                nominal_fraction=float(area[4]), nominal_grid=float(grid[4]),
                side_only_fraction=float(area[5]), side_only_grid=float(grid[5]),
                best_grid_margin_mm=float(1000*clearance[best]),
                best_grid_action_mm=(actions[best]*1000).tolist(),
                best_grid_fraction=float(grid[best]), best_old_fraction=float(area[best]),
                maximum_fraction_tested=float(area.max()),
                guided=bool(swing['guided']), recorded_fraction=float(overlap(recorded[None],rects)[0]/SOLE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    output = []
    for row in read(OLD)['rows']:
        base = args.jobs / row['id']
        if (base/'job').is_dir():
            base = base/'job'
        case = base / f"{row['history']}-{row['mode']}"
        s = read(base/'split.json')
        ctl = load([case/'trajectory.npz'], 'control')
        rr = [r for r in read(case/'b0-swings.json')
              if r['leg']==3 and tick(r['time_s'])>=tick(s['fork_s'])]
        output.append(dict(id=row['id'], history=row['history'], mode=row['mode'],
                           RR=[screen(r, ctl, s) for r in rr[:3]]))
    args.dest.write_text(json.dumps(dict(scope='rv3 A, post-hoc, fixed nominal and pose at each RR swing, 9 offsets, no re-simulation. No contact or safety claim. Registered sole fraction and full treated-cell fraction are distinct. Each swing is tested in isolation.',rows=output),indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
