"""Separate geometric load on any surface from physically active soft load on the frozen target."""
from pathlib import Path
import sys
import numpy as np
from w62.material.revisit_data import soft_mask
from w62.motion.b0 import RADIUS
from w62.motion.world import read,save
from w63.ab_native import blocks,overlap,runs
from w63.ab_target import HALF,SOLE,LOAD_N
from w63.reorient_task_geometry import STORE,ID as GEO,axes,CENTRES

ID='reorient-B-soft-footprint-opportunity-v1'
SOFT_LO=np.array([.8+HALF,-.6+HALF])
SOFT_HI=np.array([2.2-HALF,.6-HALF])

def clip(poly,n,bound):
    out=[]
    for x,y in zip(poly,poly[1:]+poly[:1]):
        sx,sy=float(x@n-bound),float(y@n-bound)
        if sx<=0.:out.append(x)
        if sx*sy<0.:out.append(x+(y-x)*sx/(sx-sy))
    return out

def intersection(nom,frame,rect):
    h=RADIUS[:2]
    z=[nom+frame@np.array(a) for a in ((-h[0],-h[1]),(h[0],-h[1]),(h[0],h[1]),(-h[0],h[1]))]
    for n,b in (([1.,0.],rect[2]),([-1.,0.],-rect[0]),([0.,1.],rect[3]),([0.,-1.],-rect[1])):
        if not z:break
        z=clip(z,np.array(n),b)
    return np.array(z)

def soft_witness(nom,frame,rect,center):
    # Clip the rotated permissible displacement box against the complete-sole soft
    # requirement. Exact positive reachability is then intersection with each source
    # strip expanded for the RR square sole. Only a numerically witnessed >=20% is issued.
    ext=np.abs(frame)@RADIUS[:2]
    lo=np.maximum(nom-ext,SOFT_LO);hi=np.minimum(nom+ext,SOFT_HI)
    goal_lo=rect[:,:2].min(axis=0)-HALF;goal_hi=rect[:,2:].max(axis=0)+HALF
    if np.any(hi<=lo) or np.any(hi<=goal_lo) or np.any(lo>=goal_hi):return False,0.,None
    # One positive-area convex piece witnesses geometric intersection. Empty and edge-only pieces do not.
    points=[];some=False
    for row in rect:
        limits=np.r_[np.maximum(lo,row[:2]-HALF),np.minimum(hi,row[2:]+HALF)]
        if np.any(limits[:2]>=limits[2:]):continue
        poly=intersection(nom,frame,limits)
        if len(poly)<3:continue
        edges=poly-poly[0]
        area=abs(np.sum(edges[:,0]*np.roll(edges[:,1],-1)-edges[:,1]*np.roll(edges[:,0],-1)))/2.
        if area<1e-14:continue
        some=True
        if not points:points.append(poly.mean(axis=0))
    if not some:return False,0.,None
    poly=intersection(nom,frame,np.r_[SOFT_LO,SOFT_HI]);points.extend(poly)
    near=np.clip((center-nom)@frame,-RADIUS[:2],RADIUS[:2]);points.append(nom+frame@near)
    edges=zip(poly,np.roll(poly,1,axis=0))
    for a,b in edges:
        d=b-a;l2=d@d
        if l2>0.:points.append(a+np.clip((center-a)@d/l2,0,1)*d)
    points.extend(nom+CENTRES@frame.T)
    pts=np.array(points)
    good=soft_mask(pts)&np.all(np.abs((pts-nom)@frame)<=RADIUS[:2]+1e-12,axis=1)
    pts=pts[good]
    if not len(pts):return some,0.,None
    area=overlap(pts,rect)/SOLE;winner=int(np.argmax(area))
    return some,float(area[winner]),pts[winner]


def main():
    raw=read(STORE/GEO/'receipt.json');rows=[]
    for row in raw['rows']:
        if 'RR_swings' not in row:
            rows.append(dict(job=row['job'],case=row.get('case'),reason=row.get('reason','missing_original')));continue
        name=row['job'];job=STORE/name;q=job/'A0C0'
        reg=read(job/'support/registration.json');tgt=reg['observed_footprint'];rect=np.array(tgt['rectangles']);center=np.array(tgt['xy'])
        cf=row['confirmation_s'];inter=row['interference_s']
        if cf is None:
            rows.append(dict(job=name,case=row['case'],reason='no_confirmed_FR_flight'));continue
        tk=[];ar=[];allow=[];xx=[];nn=[]
        for ticks,xyz,force in blocks(q):
            t=ticks*.0002;mask=t>=cf-1e-10
            if inter is not None:mask &= t<inter-1e-10
            if mask.any():
                rr=xyz[mask,3,:2];f=force[mask,3]
                tk.append(ticks[mask]);ar.append(overlap(rr,rect)/SOLE);allow.append(soft_mask(rr));xx.append(rr);nn.append(f)
            if inter is not None and ticks[-1]*.0002>=inter:break
        if not tk:
            rows.append(dict(job=name,case=row['case'],reason='contaminated_before_flight'));continue
        t,frac,soft,xy,fz=map(np.concatenate,(tk,ar,allow,xx,nn))
        load=fz>=LOAD_N
        hardpeak=np.where(load&~soft,frac,0);softpeak=np.where(load&soft,frac,0)
        periods=[(t[b-1]-t[a])*.0002 for a,b in runs(load&soft&(frac>=.2))]
        geometric=[];origin=float(reg['native_fork_point_s']);bodypoints=[]
        for s in row['RR_swings']:
            if not s['planned_in_public_uncontaminated_gap']:continue
            th=s['yaw_rad'];frame=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
            hit,fraction,point=soft_witness(np.array(s['nominal_xy']),frame,rect,center)
            if hit:bodypoints.append(dict(t=s['liftoff_s'],phase=s['phase'],body_xy=s['body_xy'],
                    nominal_xy=s['nominal_xy'],nominal_to_target_body_m=s['target_minus_nominal_body_m'],
                    mapped_witness=point,witness_fraction=fraction))
            geometric.append((hit,fraction))
        def peak(mask):
            k=int(np.argmax(mask));return dict(area_fraction=float(mask[k]),xy=xy[k].tolist() if mask[k]>0 else None,
                    t=float(t[k]*.0002) if mask[k]>0 else None,Fz_N=float(fz[k]) if mask[k]>0 else None)
        rows.append(dict(job=name,case=row['case'],material=row['material'],seed=row['seed'],reason='observed_native',
               fork_s=origin,registered_source_xy=center,confirmation_s=cf,other_foot_interference_s=inter,
               rigid_loaded_overlap_peak=peak(hardpeak),soft_loaded_overlap_peak=peak(softpeak),
               longest_contiguous_soft_load_ge20pct_s=max(periods,default=0.),native_sustained=max(periods,default=0.)>=.04-1e-9,
               geometric_reaches_any_soft=any(k[0] for k in geometric),sampled_feasible_soft_max_fraction=max((k[1] for k in geometric),default=0.),
               reachable_swings=bodypoints))
    out=STORE/ID;out.mkdir(exist_ok=True,parents=True);summary={}
    for case in 'AB':
        a=[r for r in rows if r['case']==case and r['reason']=='observed_native']
        summary[case]=dict(assigned=8,available=len(a),chart_positive_soft=sum(r['geometric_reaches_any_soft'] for r in a),
             chart_sampled_ge20pct_soft=sum(r['sampled_feasible_soft_max_fraction']>=.2 for r in a),
             rigid_loaded_ge20pct=sum(r['rigid_loaded_overlap_peak']['area_fraction']>=.2 for r in a),
             soft_loaded_positive=sum(r['soft_loaded_overlap_peak']['area_fraction']>0 for r in a),
             soft_loaded_ge20pct=sum(r['soft_loaded_overlap_peak']['area_fraction']>=.2 for r in a),
             soft_sustained=sum(r['native_sustained'] for r in a))
    save(out/'receipt.json',dict(id=ID,summary=summary,rows=rows,physical_steps=0,predictor_steps=0,formal_used=0,
        soft_center_world_domain_m=[SOFT_LO,SOFT_HI],contact_Fz_N=1.,required_sole_fraction=.2,required_continuous_load_s=.040,
        interpretation='The target never moves. Rigid-loaded footprints can geometrically overlap the registered patch at the material edge; those loads do not enter the soft-column history. Observed touchdown time is post-hoc; command witnesses are bounded by the original rotated landing box.'))
if __name__=='__main__':main()
