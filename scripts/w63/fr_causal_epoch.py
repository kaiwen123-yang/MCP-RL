"""Prospective W63 source-stance clock. Register with the native 5 kHz footprint constructor.

This class is opt-in for a new, separately named runtime. It does not modify the existing
Footprint implementation, controller, force threshold, material or physical termination.
"""
import numpy as np

from w62.material.revisit_data import soft_mask
from w63.ab_target import Footprint,SOURCE,TARGET,LOAD_N,LOAD_S,SOLE

DT_NATIVE=.0002
CLEARANCE_M=.001
VERSION='w63-source-stance-clearance-v3'

class FlightFootprint(Footprint):
    def __init__(self):
        super().__init__()
        self.clearance_start=None
        self.previous_sensed_load=True
        self.cycle_unloads=self.cycle_reloads=0
        self.before_interference_max=0.
        self.frozen_low_release=None
        self.early_competing_foot=None
        self.release_confirmed_tick=None

    def public(self,fixed=False):
        item=super().public(fixed)
        if item is not None:
            # release always denotes the first completed sample that confirms a measured flight interval.
            # The beginning of the interval is never published as if release were known then.
            item['source_epoch_version']=VERSION
        return item

    def native(self,t,fz_src,z_src,loads,rr_area,fz_rr):
        """Consume a single already completed sample at t. loads flags require Fz>=1N AND overlap."""
        dt=t-self.previous_t
        self.previous_t=t
        if dt>DT_NATIVE*1.5:
            self.clearance_start=None
            self.target_start=None
        source_load=bool(loads[SOURCE])
        if source_load!=self.previous_sensed_load:
            self.previous_sensed_load=source_load
            if source_load:self.cycle_reloads+=1
            else:
                self.cycle_unloads+=1
                if self.frozen_low_release is None:self.frozen_low_release=t
            self.log(t,'FR_threshold_reload' if source_load else 'FR_threshold_unload',Fz_N=fz_src)
        if self.release is None:
            # A different foot intruding before flight confirmation stays in the record.
            # In particular, RR cannot first load during the confirmation interval and then earn a fresh reload.
            others=[i for i in (0,2,3) if loads[i]]
            if others and self.interference is None:
                self.interference=t;self.early_competing_foot=others[0]
                self.log(t,'intervening_load',foot=others[0],feet=others,stage='before_flight_confirmation')
            if fz_src<LOAD_N and z_src>=CLEARANCE_M:
                if self.clearance_start is None:self.clearance_start=t
                if t-self.clearance_start>=LOAD_S-1e-9:
                    self.release=t
                    self.release_confirmed_tick=round(t/DT_NATIVE)
                    self.log(t,'source_released',confirmed_s=t,flight_onset_s=self.clearance_start,
                             min_airborne_span_s=LOAD_S,clearance_m=CLEARANCE_M)
            else:self.clearance_start=None
        if self.release is None:return
        other_after=[i for i in (0,1,2) if loads[i]]
        if other_after and self.interference is None:
            self.interference=t
            self.log(t,'intervening_load',foot=other_after[0],feet=other_after,stage='after_flight_confirmation')
        self.max_overlap=max(self.max_overlap,rr_area)
        self.area_time+=rr_area*dt
        if self.interference is None:self.before_interference_max=max(self.before_interference_max,rr_area)
        if rr_area>=.2*SOLE and self.interference is None:
            if self.target_start is None:self.target_start=t
            else:self.whole_sole_impulse+=fz_rr*dt
            self.loaded_s=t-self.target_start
            self.max_loaded_s=max(self.max_loaded_s,self.loaded_s)
            if self.loaded_s>=LOAD_S-1e-9 and not self.sustained:
                self.sustained=True;self.first_target=self.target_start
                self.log(t,'sustained_reload',onset_s=self.target_start,observed_s=t,gap_s=self.target_start-self.release)
        else:
            self.target_start=None;self.loaded_s=0.

    def measure(self,t,xyz,fz,yaw,fixed=False):
        if self.geometry is None:
            super().measure(t,xyz,fz,yaw,False)
            if self.geometry is None:return
        pos=np.asarray(xyz);force=np.asarray(fz);soft=soft_mask(pos[:,:2])
        self.max_sinkage=max(self.max_sinkage,float(np.maximum(-pos[soft,2],0).max(initial=0.)))
        areas=[self.overlap(pos[i,:2],fixed) if soft[i] and force[i]>=LOAD_N else 0. for i in range(4)]
        self.native(float(t),float(force[SOURCE]),float(pos[SOURCE,2]),tuple(x>0 for x in areas),
                    float(areas[TARGET]),float(force[TARGET]))

    def score(self):
        result=super().score()
        result.update(source_epoch_version=VERSION,first_low_load_or_left_footprint_s=self.frozen_low_release,
                      measured_source_load_drop_count=self.cycle_unloads,measured_source_reload_count=self.cycle_reloads,
                      first_flight_onset_s=self.clearance_start,release_observation_tick=self.release_confirmed_tick,
                      earliest_release_information_s=self.release,initial_intrusion_foot=self.early_competing_foot,
                      preinterference_max_RR_overlap_fraction=self.before_interference_max/SOLE)
        return result
