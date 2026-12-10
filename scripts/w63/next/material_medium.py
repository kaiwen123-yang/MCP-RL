"""Uncalibrated granular-bed protocol and local conservation/measurement operators.

Run without a dataset to emit the predefined preparation table and missing
measurements. This module does not generate forces, material parameters, labels
or pilot results. The current normal-only TM02 path is unchanged.
"""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json
import sys
import hashlib
import numpy as np

PREPARATION = ('fresh','normal_preload','preload_forward_shear','preload_reverse_shear')
SITE = ('center','rim','adjacent_virgin')
CLOCK = ((.5,.5),(1.09,1.18),(2.,2.),(7.,7.))
METRICS = ('normal_impulse_Ns','tangential_impulse_Ns','interface_work_J',
           'peak_depth_m','peak_pullout_N','slip_m','max_normal_N')


@dataclass
class LocalBed:
    """All four feet in a world address the same local bed.

    Inputs to advance are measured or separately calibrated signed mass exchanges,
    not generic height deltas fitted on the evaluation batch. Positive face flux
    points along the increasing local grid coordinate; external faces are explicit.
    """
    height_m: np.ndarray
    mass_kg: np.ndarray
    area_m2: np.ndarray
    last_s: float

    def advance(self, end_s, height_m, transport_x_kg, transport_y_kg):
        if end_s<=self.last_s:
            raise ValueError('Cyclic data clock must advance')
        fx=np.asarray(transport_x_kg,float)
        fy=np.asarray(transport_y_kg,float)
        ny,nx=self.mass_kg.shape
        if fx.shape!=(ny,nx+1) or fy.shape!=(ny+1,nx):
            raise ValueError('Incomplete external or interior face measurements')
        after=self.mass_kg-np.diff(fx,axis=1)-np.diff(fy,axis=0)
        boundary=fx[:,0].sum()-fx[:,-1].sum()+fy[0,:].sum()-fy[-1,:].sum()
        error=float(after.sum()-self.mass_kg.sum()-boundary)
        if not np.isfinite(after).all() or (after<0).any():
            raise ValueError('Undefined material transfer or negative remaining mass')
        updated=LocalBed(np.asarray(height_m,float).copy(),after,self.area_m2.copy(),end_s)
        return updated,dict(inward_boundary_kg=float(boundary),mass_balance_error_kg=error)

    def features(self, site, rest_density_kg_m3, history=None):
        z=float(self.height_m[site])
        if history is None:
            return dict(height_m=z)
        h_mass=float(self.mass_kg[site]/(rest_density_kg_m3*self.area_m2[site]))
        return dict(height_m=z,equivalent_mass_height_m=h_mass,
                    normal_preload_Ns=history['normal_preload_Ns'],
                    signed_pre_shear_Ns=history['signed_pre_shear_Ns'],
                    time_since_unload_s=self.last_s-history['unloaded_at_s'])


def force_path(t_s, force_N, velocity_m_s, depth_m, slip_velocity_m_s):
    """Measured left-boundary forces and velocities, with a final clock sample."""
    t=np.asarray(t_s,float)
    dt=np.diff(t)
    if np.any(dt<=0):
        raise ValueError('Nonmonotone source clock')
    f=np.asarray(force_N,float)[:-1];v=np.asarray(velocity_m_s,float)[:-1]
    impulse=np.sum(f*dt[:,None],axis=0)
    return dict(normal_impulse_Ns=float(impulse[2]),
         tangential_impulse_Ns=float(np.linalg.norm(impulse[:2])),
         signed_tangent_Ns=impulse[:2].tolist(),
         interface_work_J=float(np.sum(f*v*dt[:,None])),
         peak_depth_m=float(np.max(depth_m)),peak_pullout_N=max(0.,float(-np.min(f[:,2]))),
         slip_m=float(np.dot(np.linalg.norm(np.asarray(slip_velocity_m_s)[:-1,:2],axis=1),dt)),
         max_normal_N=float(np.max(f[:,2])))


def matched_contrasts(rows):
    """Only labels with measured geometry/age overlap in one preparation batch.

    H0 is the common measured-geometry group mean and H1 additionally reads
    preparation. Partition labels must be frozen by the experimenter before
    loading outcomes. The output is a mechanical validation, not policy value.
    """
    by_group={}
    for row in rows:
        if row['unloaded'] and row['matched_height_and_age']:
            key=tuple(row[k] for k in ('material','foot','site','gap_bin','height_bin','rate_bin','boundary'))
            by_group.setdefault(key,[]).append(row)
    report=[]
    for key,group in by_group.items():
        batches={q['preparation_batch'] for q in group}
        for batch in sorted(batches):
            train=[q for q in group if q['preparation_batch']!=batch]
            test=[q for q in group if q['preparation_batch']==batch]
            if {x['preparation'] for x in train}!=set(PREPARATION):
                continue
            for q in test:
                matching=[x for x in train if x['preparation']==q['preparation']]
                if len(matching)<2:
                    continue
                row=dict(group=key,heldout=batch,preparation=q['preparation'],metrics={})
                for k in METRICS:
                    ref=np.asarray([x[k] for x in matching],float)
                    row['metrics'][k]=dict(error_H0=float(np.mean([x[k] for x in train])-q[k]),
                         error_H1=float(np.mean(ref)-q[k]),within_preparation_sd=float(np.std(ref,ddof=1)))
                report.append(row)
    return report


def main(path):
    table=[dict(id=f'cyclic-{i:02d}',preparation=a,site=s,gap_min_s=g[0],gap_max_s=g[1],
                history_frame='positive shear along predicted RR travel',status='no_measured_input')
           for i,(a,s,g) in enumerate(product(PREPARATION,SITE,CLOCK),1)]
    cfg=dict(schema='w63-new-medium-measurement-design-v2',
       implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       scope='Protocol cells only, not robot jobs or a sample-size prescription. No fitted force law or closed-loop claims.',
       available_inputs='W61 procedurally generated coupons and W63 simulated TM02 contacts; no matched granular-bed or measured foam/gel cycles identified in tracked sources and W63 job data.',
       exclusions='TM02 six-component strain and shear cycle simulations have no independently prepared granular bed. A unilateral TM02 contact has no plastic tangential memory.',
       table=table,required_per_batch=['material','specimen','preparation_batch','preparation','initial_density_kg_m3',
          'moisture_fraction','boundary','bed_thickness_m','foot','contact_geometry','normal_rate_m_s',
          'preload_time_s','preload_force_N','pre_shear_displacement_m','pre_shear_axis','unloaded','unloaded_at_s',
          'site','gap_bin','actual_gap_s','height_bin','measured_height_map_m','age_s','matched_height_and_age',
          'rate_bin','position_uncertainty_m','clock_uncertainty_s','force_uncertainty_N','sensor_calibration_id',
          't_s','force_xyz_N','moment_xyz_Nm','bottom_xyz_m','velocity_m_s','slip_velocity_m_s','failure_mode'],
       baseline='Rigid zero reference and fresh re-preparation at each speed, foot and preparation batch. Reload only after confirmed full unloading. Match age and height using metrology resolution before viewing outcomes.',
       calibration='Use measured loading-rate and safe normal-force strata. Use new preparation batches for independent validation. Compare H0 vs H1 and repeated preparation scatter before fitting any extra state. No recovery constant assumed.',
       fast_model='Finite-volume face exchanges and surface observations. Geometry-only H0; H1 mass, directional shear dose and elapsed time are conditional on independent data. No flux or traction closure estimated.',
       reference='Independent same-medium MPM or independent measured contact data required for mechanics. Two executable calibrated dynamics implementations required for strategy ranking.',
       outputs=list(METRICS)+['force_torque_time_series','hysteresis_loop','fracture_or_rim_failure','signed_shear_impulse_Ns'],
       measured_data_rows=0,calibrated_models=0,executed_protocol_cells=0,same_medium_cross_model_verified=False,
       blockers=['No independent same-material cyclic contact records and sensor error model','No validated second executable dynamics model'],
       prescribed_clock_source='S1_W63_NEXT_V2_20261210.md R3',new_physics_steps=0,policy_queries=0,hardware_commands=0)
    path.write_text(json.dumps(cfg,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
