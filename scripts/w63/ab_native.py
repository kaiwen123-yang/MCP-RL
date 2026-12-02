"""Recount continuous native load/reload on immutable development recordings."""
from pathlib import Path
import numpy as np

from w62.material.revisit_data import soft_mask
from w63.ab_target import HALF, SOLE, LOAD_N, LOAD_S


def blocks(directory):
    for mf,af in zip(sorted(directory.glob('material-*.npz')),sorted(directory.glob('actuation-*.npz')),strict=True):
        with np.load(mf) as m,np.load(af) as a:
            foot=m['foot']
            act=a['signal']
            yield np.rint(foot[:,1]/.0002).astype('int64'),foot[:,6:18].reshape(-1,4,3),act[:,27:37:3]


def runs(mask):
    boundaries=np.diff(np.r_[False,mask,False].astype('i1'))
    return zip(np.flatnonzero(boundaries==1),np.flatnonzero(boundaries==-1))


def native_prefix(directory,registration):
    pub=registration['observed_footprint']
    if pub is None:return dict(registered=False)
    target_tick=round(pub['t_reg']/.0002)
    times=[];loads=[]
    for ticks,xyz,normal in blocks(directory):
        mask=ticks<=target_tick
        times.extend(ticks[mask]);loads.extend((soft_mask(xyz[:,1,:2])&(normal[:,1]>=LOAD_N))[mask])
    times=np.asarray(times);loads=np.asarray(loads)
    last=next(((a,b) for a,b in runs(loads) if times[b-1]==target_tick),None)
    duration=float((times[last[1]-1]-times[last[0]])*.0002) if last else 0.
    return dict(registered=True,t_reg=pub['t_reg'],native_consecutive_span_s=duration,
                sampled_control_label_s=.04,meets_native_40ms=duration>=LOAD_S-1e-9)


def overlap(xy,rects):
    arr=np.zeros(len(xy));r=np.asarray(rects)
    nearby=np.all((xy+HALF>=r[:,:2].min(axis=0))&(xy-HALF<=r[:,2:].max(axis=0)),axis=1)
    if nearby.any():
        p=xy[nearby,None,:]
        wh=np.maximum(0.,np.minimum(r[None,:,2:],p+HALF)-np.maximum(r[None,:,:2],p-HALF))
        arr[nearby]=np.sum(wh[:,:,0]*wh[:,:,1],axis=1)
    return arr


def native_query(directory,r,prefix):
    target=r.get('registered_target')
    if r.get('source_missing',True) or target is None:
        return dict(source_missing=True,native_mechanism_confirmed=False)
    rects=target['rectangles']
    parts=[]
    for tick,xyz,normal in blocks(directory):
        area=np.column_stack([overlap(xyz[:,leg,:2],rects) for leg in range(4)])
        load=(normal>=LOAD_N)&soft_mask(xyz[:,:,:2])
        parts.append((tick,load,area))
    if not parts:return dict(source_missing=False,native_mechanism_confirmed=False,native_samples=0)
    tick,on,area=map(np.concatenate,zip(*parts))
    release_rows=np.flatnonzero(~on[:,1]|(area[:,1]==0))
    if not len(release_rows):return dict(source_missing=False,native_mechanism_confirmed=False,native_samples=len(tick),release_s=None)
    start=release_rows[0]
    other=np.flatnonzero(np.any(on[start:,:3]&(area[start:,:3]>0),axis=1))
    stop=start+int(other[0]) if len(other) else len(tick)
    region=(area[start:stop,3]>=.2*SOLE)&on[start:stop,3]
    durations=[((tick[start+b-1]-tick[start+a])*.0002,tick[start+a]*.0002) for a,b in runs(region)]
    first=next(((length,t) for length,t in durations if length>=LOAD_S-1e-9),None)
    release=tick[start]*.0002
    # Within the same previously registered area a source may become genuinely
    # 40 ms old after the old fork. Report that time; never move the historical fork.
    additional=max(0.,LOAD_S-prefix.get('native_consecutive_span_s',0.))
    qualify=r['query_start_s']+additional
    qualified=bool(prefix.get('registered') and qualify<release-1e-10)
    return dict(native_source_qualified_by_s=float(qualify) if qualified else None,
         strict_original_fork_meets_40ms=bool(prefix.get('meets_native_40ms')),
         later_source_and_reload_measured=bool(qualified and first is not None),source_missing=False,native_samples=len(tick),release_s=float(release),
         interference_s=float(tick[stop]*.0002) if stop<len(tick) else None,
         maximum_loaded_overlap_fraction=float(np.max(np.where(on[start:stop,3],area[start:stop,3]/SOLE,0.),initial=0.)),
         maximum_sustained_span_s=float(max((d[0] for d in durations),default=0.)),
         first_40ms_onset_s=None if first is None else float(first[1]),achieved_gap_s=None if first is None else float(first[1]-release),
         native_mechanism_confirmed=bool(prefix.get('meets_native_40ms') and first is not None))

