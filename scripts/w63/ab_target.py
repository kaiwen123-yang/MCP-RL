"""Causal registration from completed measured sole boundaries and total foot loads at the completed native sample clock."""
import numpy as np

from w62.material.belief import CELL, SOLE
from w62.material.revisit_data import soft_mask

DT = .002
HALF = np.sqrt(SOLE) / 2
SOURCE, TARGET = 1, 3
LOAD_N = 1.
LOAD_S = .040


def strips(centres):
    """Exact disjoint rectangular decomposition of the union of observed square soles."""
    centres = np.asarray(centres, dtype=float)
    low, high = centres - HALF, centres + HALF
    xs = np.unique(np.r_[low[:, 0], high[:, 0]])
    boxes = []
    for left, right in zip(xs[:-1], xs[1:]):
        use = (low[:, 0] < right) & (high[:, 0] > left)
        intervals = sorted(zip(low[use, 1], high[use, 1]))
        if not intervals:
            continue
        lo, hi = intervals[0]
        for a, b in intervals[1:]:
            if a > hi:
                boxes.append([left, lo, right, hi])
                lo = a
            hi = max(hi, b)
        boxes.append([left, lo, right, hi])
    return np.asarray(boxes)


class Footprint:
    def __init__(self):
        self.source_samples = []
        self.geometry = None
        self.release = None
        self.interference = None
        self.audit = []
        self.geometry_type = 'dynamic'
        self.max_overlap = self.area_time = self.max_loaded_s = self.loaded_s = 0.
        self.whole_sole_impulse = self.source_impulse = 0.
        self.sustained = False
        self.first_target = None
        self.target_start = None
        self.event_serial = 0
        self.events = []
        self.max_sinkage = 0.
        self.previous_t = 0.
        self.closed = False

    def log(self, clock, kind, **data):
        self.event_serial += 1
        row = dict(serial=self.event_serial, t=float(clock), event=kind, **data)
        self.events.append(row)
        return row

    def geometry_at(self, fixed=False):
        if fixed:
            lo = CELL * np.array([60, -7])
            return np.array([[*lo, *(lo+CELL)]])
        return self.geometry

    def overlap(self, xy, fixed=False):
        r = self.geometry_at(fixed)
        if r is None:
            return 0.
        size = np.maximum(0, np.minimum(r[:, 2:], xy+HALF)-np.maximum(r[:, :2], xy-HALF))
        return float(np.sum(size[:, 0]*size[:, 1]))

    def public(self, fixed=False):
        if self.geometry is None:
            return None
        r = self.geometry_at(fixed)
        area = np.prod(r[:, 2:]-r[:, :2], axis=1)
        centre = np.average((r[:, :2]+r[:, 2:])/2, axis=0, weights=area)
        return dict(source_leg=SOURCE, target_leg=TARGET, t_reg=self.t_reg, source_start=self.start,
                    release_s=self.release, xy=centre.tolist(), rectangles=r.tolist(),
                    registration='measured-FR-union-native-interval-v2', world_frame=True)

    def measure(self, t, xyz, fz, yaw, fixed=False):
        dt = t-self.previous_t
        self.previous_t = t
        soft = soft_mask(xyz[:, :2])
        self.max_sinkage = max(self.max_sinkage, float(np.maximum(-xyz[soft, 2], 0.).max(initial=0.)))
        source_on = bool(soft[SOURCE] and fz[SOURCE] >= LOAD_N)
        if self.geometry is None:
            if self.closed:
                return
            if not source_on:
                self.source_samples.clear()
                return
            self.source_samples.append((t, xyz[SOURCE, :2].copy(), float(fz[SOURCE])))
            if t-self.source_samples[0][0] < LOAD_S-1.e-10:
                return
            centres = [x[1] for x in self.source_samples]
            delta = np.median(centres, axis=0)-xyz[TARGET, :2]
            fwd = np.array([np.cos(yaw), np.sin(yaw)])
            along, cross = delta @ fwd, delta @ np.array([-fwd[1],fwd[0]])
            # Route permits up to 0.70 m of translation; lateral action has finite support width.
            if not (-.04 <= along <= .70 and abs(cross) <= .065):
                self.log(t,'source_candidate_rejected',along_m=float(along),cross_m=float(cross))
                self.source_samples.clear()
                return
            self.geometry = strips(centres)
            self.t_reg, self.start = float(t), float(self.source_samples[0][0])
            self.source_impulse = float(np.trapz([x[2] for x in self.source_samples],x=[x[0] for x in self.source_samples]))
            self.log(t,'source_registered',start_s=self.start,source_leg=SOURCE,whole_sole_impulse_Ns=self.source_impulse,
                     cell_impulse_Ns=None,n_observed=len(centres),projection_m=[float(along),float(cross)])
        selected = self.geometry_at(fixed)
        inside_source = source_on and self.overlap(xyz[SOURCE,:2], fixed) > 0.
        if not inside_source and self.release is None:
            self.release = float(t)
            self.log(t,'source_released',selected_geometry=self.geometry_type)
        if self.release is None:
            return
        inside_target = fz[TARGET] >= LOAD_N and soft[TARGET]
        area = self.overlap(xyz[TARGET,:2], fixed) if inside_target else 0.
        if self.interference is None:
            for leg in (0, 1, 2):
                if soft[leg] and fz[leg] >= LOAD_N and self.overlap(xyz[leg,:2],fixed) > 0.:
                    self.interference = float(t)
                    self.log(t,'intervening_load',foot=leg)
                    break
        self.max_overlap = max(self.max_overlap, area)
        self.area_time += area*dt
        if area/SOLE >= .2 and self.interference is None:
            if self.target_start is None:
                self.target_start = float(t)
            else:
                self.whole_sole_impulse += float(fz[TARGET])*dt
            self.loaded_s = t-self.target_start
            if self.loaded_s >= LOAD_S-1.e-9 and not self.sustained:
                self.sustained = True
                self.first_target = self.target_start
                self.log(t,'sustained_reload',onset_s=self.target_start,gap_s=self.target_start-self.release)
        else:
            self.loaded_s = 0.
            self.target_start = None
        self.max_loaded_s = max(self.max_loaded_s, self.loaded_s)

    def score(self):
        return dict(source_registered=self.geometry is not None, release_s=self.release,
                    interference_s=self.interference, first_sustained_onset_s=self.first_target,
                    achieved_gap_s=None if self.first_target is None else self.first_target-self.release,
                    max_overlap_m2=self.max_overlap,max_overlap_fraction=self.max_overlap/SOLE,
                    area_time_m2_s=self.area_time,max_loaded_s=self.max_loaded_s,
                    target_whole_sole_impulse_Ns=self.whole_sole_impulse,
                    cell_resolved_impulse_Ns=None,sustained=self.sustained,
                    source_samples=self.source_samples,events=self.events)

