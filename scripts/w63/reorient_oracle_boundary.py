"""Independent native unload readback for the eight predeclared A parents; zero robot steps."""
import hashlib
from pathlib import Path
import sys
import numpy as np

from w62.motion.world import save
from w63.ab_native import blocks
from w63.fr_causal_epoch import FlightFootprint
from w63.reorient_oracle import CONFIG,STORE,read


def one(parent):
    root=STORE/parent['registered_job'];d=root/'A0C0';f=d/'result.json'
    row=dict(parent=parent['registered_job'],case='A',material=parent['material'],seed=parent['seed'])
    if not f.is_file():return dict(row,status='unsealed')
    r=read(f);reg=read(root/'support/registration.json')
    if r['source_missing'] or reg['observed_footprint'] is None:return dict(row,status='source_missing')
    pub=reg['observed_footprint'];clock=FlightFootprint()
    clock.t_reg=pub['t_reg'];clock.start=pub['source_start'];clock.geometry=np.array(pub['rectangles'])
    clock.previous_t=clock.t_reg-.0002;start=round(clock.t_reg/.0002)
    for part in (root/'support',d):
        for ticks,xyz,fz in blocks(part):
            for i in np.flatnonzero(ticks>=start):
                t=ticks[i]*.0002
                clock.measure(t,xyz[i],fz[i],0.)
                if clock.release is not None:break
            if clock.release is not None:break
        if clock.release is not None:break
    if clock.release is None:return dict(row,status='no_confirmed_flight')
    target_tick=int(np.ceil(clock.release/.002-1e-9))
    for p in sorted(d.glob('material-*.npz')):
        with np.load(p) as z:
            ft=z['foot']
            if ft[-1,1]+1e-6<target_tick*.002: continue
            a=z['cells'];a=a[np.rint(a[:,0].astype(float)/.002)==target_tick]
        if not len(a):continue
        lo=.02*a[:,1:3];rect=clock.geometry
        polygon=np.maximum(0.,np.minimum(rect[None,:,2:],lo[:,None,:]+.02)-np.maximum(rect[None,:,:2],lo[:,None,:]))
        area=np.prod(polygon,axis=2).sum(1)
        sel=(area>0)&(a[:,10]==1)
        if not sel.any():return dict(row,status='no_previously_FR_owned_cells')
        return dict(row,status='observed',source_sha256=r['source_prefix_sha256'],
            registration_sha256=hashlib.sha256((root/'support/registration.json').read_bytes()).hexdigest(),
            native_source_file=str(p),source_chunk_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            confirmed_release_s=clock.release,frame_s=target_tick*.002,cell_count=int(sum(sel)),area_m2=float(area[sel].sum()),
            selected_cell_keys=a[sel,1:3].astype(int).tolist(),loaded_selected_cells=int(a[sel,9].sum()),
            max_abs_stress_MPa=float(abs(a[sel,7:9]).max()),max_cell_force_N=float(abs(a[sel,12]).max()),
            area_weighted_residual_m=float(np.average(-.05*a[sel,3],weights=area[sel])),
            first_interference_s=clock.interference,age_since_confirmed_release_s=target_tick*.002-clock.release)
    return dict(row,status='matching_material_frame_absent')


def main():
    rows=[one(parent) for parent in read(CONFIG)['parents']]
    save(STORE.parent/'reorientation-20261203/native-A-unload.json',dict(
        rows=rows,registered_denominator=8,source='existing P2 A0C0 trajectories; post-confirmation material-state readback',
        physics_steps=0,formal_used=0,selection_uses_outcomes=False,
        boundary='Diagnostic reference for new matched physical interventions; this recording has no fresh-patch control.'))
    print([(r['parent'],r['status'],round(1.e6*r.get('area_weighted_residual_m',0.),3)) for r in rows])


if __name__=='__main__':main()
