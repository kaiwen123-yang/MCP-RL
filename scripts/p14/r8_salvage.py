"""R8 recovery ledger. Keep the original raw rows and frozen releases immutable."""
from .common import *
from . import j8_plant as p,j8_learn as learn,r8_checkpoint as cp
import numpy as np,os,shutil

def linked(src,dst):
    check(src.is_file()and not src.is_symlink()and not dst.exists(),'durable source')
    os.link(src,dst)
    check(src.samefile(dst),'source changed')

def remember(folder,name,v,x,c,y):
    f=folder/('checkpoint-'+name+'.npz')
    cp.save_npz(f,x=x,c=c,y=y)
    put(folder/('checkpoint-'+name+'.json'),dict(row=v,features=sha(f)))

def get_checkpoint(paths,dst,name):
    for prev in paths:
        marker=prev/('checkpoint-'+name+'.json')
        if not marker.is_file():continue
        z=read(marker);r=z['row'];f=marker.with_suffix('.npz')
        check(sha(f)==z['features'],'checkpoint mismatch')
        src=prev/(r['saved_as']+'.npz')
        if not src.exists():src=BASE/r['source_path']
        check(sha(src)==r['trajectory_sha256'],'motion drift')
        if not (dst/src.name).exists()and 'source_path'not in r:linked(src,dst/src.name)
        with np.load(f)as data:return r,data['x'],data['c'],data['y']

def solve_tree(out,i,h,start,prior):
    d,worlds,r=p.mission(i)
    env=p.w2.sim.environment(p.LIB);variants=p.configs('tree')
    records=[];xs=[];cs=[];ys=[];prefix={};fresh=0
    for j,(name,(rule,setting))in enumerate(variants.items()):
        put(out.parent/'live.json',dict(at=now(),stage='tree',field=h,arm=name,completed=j,planned=18))
        row=get_checkpoint(prior,out,name)
        if row is None:
            src=next((z/(name+'.npz')for z in prior if (z/(name+'.npz')).is_file()),None)
            if src is not None:
                row=cp.replay_label(src,i,h,j,start)
                if i!=16547 or '4dc2c78b937c'not in str(src):linked(src,out/src.name)
        if row is not None:
            a,x,v,y=row
        else:
            # A forced-action miss is a censored measurement. Only the missing
            # assigned intervention is retried, never an unsuccessful motion.
            for attempt in range(4):
                a,arr,x0,c0,y=p.run(env,start,d,worlds[h],r,{},rule,setting)
                fresh+=1
                preok=a['event']<0 or a['first_probe8']==p.core.PRE[rule[1]]
                postok=a['consumed']<0 or a['first_action']==rule[2]
                if preok and postok:break
                check(any(z['probe_miss']or z['post_miss']for z in a['events8']),'intervention mismatch without miss')
                m=out/(name+'-censored-'+str(attempt))
                m.mkdir();p.w2.store_trace(m/'motion.npz',*arr)
                cp.save_npz(m/'trace.npz',events=x0,midpoint=c0,y=y)
                put(m/'censored.json',a)
            else:raise ValueError('repeated local budget misses, no substitute action')
            x=np.zeros((p.SLOTS,272));v=np.zeros((p.SLOTS,6,6))
            x[0],v[0]=x0[0],c0[0]
            a.update(variant=name,key=name,field=h,pre=a['first_probe8'],event_index=j,saved_as=name,
                     trajectory_sha256=p.w2.store_trace(out/(name+'.npz'),*arr))
        check(np.isfinite(x).all()and np.isfinite(y).all() and np.isfinite(v).all(),'invalid labels')
        check(a['event']<0 or x[0,250]==p.core.PRE[rule[1]],'forced probe')
        check(a['consumed']<0 or x[0,254]==rule[2],'forced selection')
        check(np.array_equal(x[0,:248],prefix.setdefault(rule[1],x[0,:248])),'same input under post intervention')
        check(not xs or np.array_equal(x[0,:100],xs[0][0,:100]),'same pre input')
        remember(out,name,a,x,v,y);records.append(a);xs.append(x);cs.append(v);ys.append(y)
    f=out/'trace.npz'
    cp.save_npz(f,events=np.stack(xs),midpoint=np.stack(cs),y=np.stack(ys),arms=list(variants))
    return dict(parent=i,field=h,mission=d,material=worlds[h],rows=records,comparisons=[],
                digest=sha(f),physical=18,new_full_rollouts=fresh,
                reused=sum('recovered_from'in r for r in records),saved=len(records))

def entry(out,prior,i,extended):
    for src in prior:
        if (src/'integration.npz').is_file():
            f=src/'integration.npz';linked(f,out/f.name)
            with np.load(f)as z:
                check(np.isfinite(z['state']).all()and np.isfinite(z['q0']).all(),'state')
                return (z['q0'],z['state']),0
    from .m_run import fresh
    return fresh(out,i,j8=extended),1
