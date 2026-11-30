"""A common, event-committed diagonal and footprint library for W62 policies and planners."""
import json
from pathlib import Path

import numpy as np

from s1_w54_f_r52_backend import STAND_PHASES, quintic

ROOT = Path(__file__).resolve().parents[3]
SPEC = json.loads((ROOT/'experiments/terrain_memory/w62/motion/b0.json').read_text())
TRANSFER = np.asarray(SPEC['transfer_center'])
RADIUS = np.asarray(SPEC['transfer_radius'])
CELL = SPEC['cell_width_m']
HALF_SOLE = np.sqrt(SPEC['sole_area_m2']) / 2.


def action_map(mode, raw):
    origin, radius = (SPEC['hold_center'], SPEC['hold_radius']) if mode == 1 else (TRANSFER, RADIUS)
    return np.asarray(origin) + np.asarray(radius) * np.tanh(raw)


def resolved_offset(leg, landing_xyz, rotation, mode, physical, registered_target):
    """Shared nominal and realized endpoint map; signed lateral displacement follows each side."""
    forward = np.asarray(rotation)[:2, 0]
    forward = forward / np.linalg.norm(forward)
    frame = np.column_stack((forward, [-forward[1], forward[0]]))
    shift = np.array([physical[0], (1 if leg in (0, 2) else -1)*physical[1]])
    guided = False
    if mode == 2 and leg in (1, 3) and registered_target is not None:
        target = frame.T @ (np.asarray(registered_target) - np.asarray(landing_xyz[:2]))
        allowance = (HALF_SOLE + CELL/2.)*np.abs(frame).sum(axis=0)
        if np.all(np.abs(target) <= RADIUS[:2] + allowance):
            shift += target
            guided = True
    shift = np.clip(shift, -RADIUS[:2], RADIUS[:2])
    return np.r_[frame @ shift, 0.], float(physical[2]), guided


def add_to_swing(swing, change, apex):
    zero = np.zeros(3)
    half = .1
    midpoint = .5*change + [0., 0., apex]
    speed = change/(2.*half)
    swing['rise'] += quintic(zero, zero, zero, midpoint, speed, zero, half)
    swing['fall'] += quintic(midpoint, speed, zero, change, zero, zero, half)
    swing['landing'] = swing['landing'] + change


class FootprintB0:
    """Consumers implement w62_decide(t,mission,mq,grf,mask), returning mode and SI parameters."""
    def __init__(self, *args, **kwargs):
        self.w62_mode = None
        self.w62_previous_mode = -1
        self.w62_action = TRANSFER.copy()
        self.w62_next_decision = 0.
        self.w62_decisions = []
        self.applied_trajectories = []
        super().__init__(*args, **kwargs)
        key = self.cfg.get('w62', {}).get('target_world_key', SPEC['target_default_world_key'])
        self.w62_target_xy = None if key is None else CELL*(np.asarray(key) + .5)

    def w62_decide(self, t, mission, mq, grf, mask):
        return 2, TRANSFER.copy()

    def _new_handover_request(self, t, mission, mq, material_info, grf):
        super()._new_handover_request(t, mission, mq, material_info, grf)
        self.w62_mode = None
        self.w62_action = TRANSFER.copy()

    def _update_schedule(self, t, data, mq, mission, soft, material_info, observed, grf):
        walking = mission.phase not in STAND_PHASES and self.walk_origin is not None
        all_down = np.all((self.event_mode == 'stance') & self.confirmed & observed)
        due = self.w62_mode is None or self.w62_mode == 1 and t+1.e-10 >= self.w62_next_decision
        if walking and all_down and due:
            mask = np.array([True, self.w62_previous_mode != 1, True])
            self.plan_publication = self.timing_query_plan(t, mq, mission)
            choice = self.w62_decide(t, mission, mq, grf, mask)
            if choice is not None and choice[0] is not None:
                mode, action = choice
                self.w62_mode = self.w62_previous_mode = int(mode)
                self.w62_action = np.asarray(action, dtype=float).copy()
                if not mask[mode]:
                    raise ValueError('Repeated B0 support hold')
                self.w62_next_decision = t + self.w62_action[3]
                self.transfer_start = None
                self.transfer_fraction = 0.
                self.next_liftoff = self.w62_next_decision
                self.w62_decisions.append(dict(time_s=t, mode=int(mode), action=self.w62_action.tolist(),
                                               pair=self.next_pair.tolist(), phase=mission.phase))
        if self.w62_mode == 1:
            self.transfer_start = None
            self.transfer_fraction = 0.
            self.next_liftoff = max(self.next_liftoff, t + self.cfg['contact_events']['load_transfer_ramp_s'] + .002)
        return super()._update_schedule(t, data, mq, mission, soft, material_info, observed, grf)

    def _foot_shift(self, t, leg, nominal, mq):
        return resolved_offset(leg, nominal, mq['R'], self.w62_mode,
                               self.w62_action, self.w62_target_xy)

    def _start_swing(self, t, leg, data, mq, mission, soft, material_info):
        super()._start_swing(t, leg, data, mq, mission, soft, material_info)
        swing = self.swing[leg]
        nominal = swing['landing'].copy()
        change, apex, guided = self._foot_shift(t, leg, nominal, mq)
        add_to_swing(swing, change, apex)
        self.applied_trajectories.append(dict(time_s=t, leg=int(leg), mode=self.w62_mode,
            nominal=nominal.tolist(), landing=swing['landing'].tolist(), delta_m=change.tolist(),
            guided=bool(guided), apex_change_m=apex, target_xy=None if self.w62_target_xy is None
            else self.w62_target_xy.tolist(), planned_touchdown_s=float(swing['end'])))

    def _forecast_events(self, t, end_time, mq, mission):
        events = super()._forecast_events(t, end_time, mq, mission)
        if self.w62_mode in (0, 2):
            for leg in self.next_pair:
                for start, end, swing in events[leg]:
                    if swing is not self.swing[leg] and start >= t-1.e-10 and 'rise' in swing:
                        change, apex, _ = self._foot_shift(t, leg, swing['landing'], mq)
                        add_to_swing(swing, change, apex)
                        break
        return events
