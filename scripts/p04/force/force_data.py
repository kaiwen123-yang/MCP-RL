"""Go2 R1/R2 loader. Only sensor_history() can construct the model input."""
from pathlib import Path
import os, json, hashlib, csv
import numpy as np
from scipy.spatial.transform import Rotation

VERSION='go2-force-v1'
R1=(0,1,2,3,4,5,6,8,9,10,11,12,14,15,16,17,18,20,21,22,23)
VAL=(1,8,11,12,21,22)
R2=(0,1,2,3,4,6,7,8,9,10,11)
LAG=1
DIM=39
HISTORY=9
FIRST=21
CHANNELS=['q12','dq12','previous_applied_position_target12','body_gyro3']
COLUMNS='t,qpos19,qvel18,applied_ctrl12,total_torque12,foot_xyz12,grf12,planned_grf12,contact4,planned_contact4,material_mask4,ctl_wall_s'
def require(cond,msg):
    if not cond:raise ValueError(msg)
def read(path):return json.loads(Path(path).read_bytes())
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(1048576),b''):h.update(buf)
    return h.hexdigest()
def native(x):
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)
def save(path,data):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,default=native)+'\n',encoding='utf8')
    tmp.replace(path)
def table(path,rows):
    require(rows,'empty output table')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,'w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow(row)
def report(msg):
    print(json.dumps(msg,ensure_ascii=False,allow_nan=False,default=native),flush=True)
def sensor_history(q,v,u,gyro):
    """At decision k use positions/rates/gyro through k-1 and targets through k-2.
    Row i (sample stamp i) uses u[i-1]. The model sees rows k-9 ... k-1.
    Gyro integration begins at the branch origin with identity attitude."""
    q,v,u,gyro=(np.asarray(z,dtype='d') for z in (q,v,u,gyro))
    n=len(q);require(q.shape==v.shape==u.shape==(n,12) and gyro.shape==(n,3),'input grid')
    obs=np.column_stack([q,v,np.vstack([np.zeros((1,12)),u[:-1]]),gyro])
    rot=Rotation.from_rotvec(.002*(.45*gyro[:-1]+.55*gyro[1:])).as_matrix()
    R=np.empty((n,3,3));R[0]=np.eye(3)
    for i,ri in enumerate(rot,1):R[i]=R[i-1]@ri
    a,b,c=np.moveaxis(q.reshape(-1,4,3),2,0)
    dx=-.213*np.cos(b+c)+.002*np.sin(b+c)
    dz=.213*np.sin(b+c)+.002*np.cos(b+c)
    jac=np.stack([dx,-np.sin(a)*dz,np.cos(a)*dz],axis=2)
    jz=np.einsum('ti,tki->tk',R[:,2],jac)
    tau=np.clip(60*(u[:-1,2::3]-q[1:,2::3])-5*v[1:,2::3],-45.43,45.43)
    normal=np.maximum(0.,-jz[1:]*tau/(jz[1:]**2+.02**2))
    pd=np.zeros((n,4));pd[2:]=normal[:-1]
    mean=np.zeros((n,4));mean[10:]=np.lib.stride_tricks.sliding_window_view(pd[2:],9,axis=0).mean(-1)
    return obs.astype('f'),pd.astype('f'),mean.astype('f')
def first_run(mask,n):
    if len(mask)<n:return None
    v=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask,n).all(-1))
    return int(v[0])+n-1 if len(v) else None
def sustained(fz,threshold,n):
    bad=np.concatenate([np.zeros((1,4),dtype='i'),np.cumsum(fz<threshold,axis=0,dtype='i')])
    # Raw indices 10*k-201 through 10*k-1 inclusive. Label only.
    end=np.arange(FIRST,n)*10
    y=np.zeros((n,4),dtype='f')
    y[FIRST:]=bad[end]==bad[end-201]
    return y
def events_for(r,raw,t0,n,threshold):
    """Reconstruct the primary post-release labels and track incomplete follow-up."""
    b=r['window'][1];rel=b-t0
    lifts=[e for e in r['contacts'] if e['kind']=='liftoff_committed' and round(e['time_s']*500)>=b]
    items=[]
    for j,m in enumerate(r.get('post_release_pair_events',[])[:2]):
        pair=m['pair'];lift=rel+int(round(m['lift_ms']/2))
        require(m['ids']==lifts[j]['target_event_ids'],'event ID')
        nextlift=round(lifts[j+2]['time_s']*500)-t0 if len(lifts)>j+2 else None
        end=min(n,nextlift if nextlift is not None else n)
        touches=m['touches_after_ms'];truth=m['confirmed_load_ms']
        base=max(touches) if None not in touches else None
        computed=None
        if base is not None:
            origin=rel*10+round(base*5)
            stop=10*nextlift-1 if nextlift is not None else len(raw)
            ix=first_run((raw[max(0,origin-1):stop,pair]>=threshold).all(1),201)
            if ix is not None:computed=(origin+ix-rel*10)/5.
        require((truth is None and computed is None) or
                (truth is not None and computed is not None and abs(truth-computed)<1.e-4),'registered 5 kHz label mismatch')
        censored=bool((truth is None and nextlift is None and not r['completed']) or end<=lift
                      or (truth is not None and 2*(end-1-rel)<truth))
        items.append(dict(ordinal=j+1,pair=pair,lift=lift,end=end,truth_ms=truth,last_touch_ms=base,
                          censored=censored,lift_ms=m['lift_ms']))
    return items
def load_branch(d,par,pin,row,split):
    d=Path(d);r=read(d/'result.json')
    require(r['parent_sha256']==pin and r['clock_sha256']==row['clock_sha256']==sha(d/'signals.npz'),f'changed {d}')
    with np.load(d/'trajectory.npz',allow_pickle=False) as z:
        require(str(z['fields'])==COLUMNS,'column contract')
        a=z['control']
    with np.load(d/'signals.npz',allow_pickle=False) as z:
        tr=z['trace'];raw=z['raw_fz'];meas=z['measured']
        applied=z['applied_ctrl'] if 'applied_ctrl' in z else None
    n=len(a);spec=par['spec'];t0=par['stamp']['ticks']
    require(n>FIRST and a.shape==(n,111) and len(tr)>=n and len(meas)>=n and len(raw)>=(n-1)*10,'partial recording '+str(d))
    require(np.array_equal(tr[:n,0],t0+np.arange(n)) and np.array_equal(np.rint(a[:,0]*500),tr[:n,0]),'control clock')
    require(np.array_equal(a[:,76:86:3],meas[:n].astype('f')),'feedback mismatch')
    if applied is not None:require(np.array_equal(applied[:n].astype('f'),a[:,38:50]),'command mismatch')
    require(np.isfinite(a[:,:86]).all() and np.isfinite(raw).all(),'nonfinite retained samples')
    x,pd,avg=sensor_history(a[:,8:20],a[:,26:38],a[:,38:50],a[:,23:26])
    threshold=float(par['mass']*9.81*.1)
    y=meas[:n].astype('f')
    held=sustained(raw,threshold,n)
    transition=np.any((y[1:]>=threshold)!=(y[:-1]>=threshold),axis=1)
    around=np.convolve(np.r_[False,transition].astype('i'),np.ones(21,'i'),mode='same')>0
    events=events_for(r,raw,t0,n,threshold)
    prefix='R2' if split=='stress' else 'R1'
    meta=dict(split=split,parent=f"{prefix}-{spec['parent']:02d}",branch=d.name,route=spec['route'],case=spec['case'],
             load_kg=spec.get('load_kg'),bias_rad=spec.get('bias_rad'),n=n,cut_first=FIRST,
             pause=r['window'][0]-t0,release=r['window'][1]-t0,threshold=threshold,
             raw_n=len(raw),extra_trace_rows=len(tr)-n,completed=r['completed'],stop=r['stop'],events=events,
             source=str(d),clock=r['clock_sha256'],trajectory=sha(d/'trajectory.npz'),result=sha(d/'result.json'),
             parent_hash=pin,strict_history_sha=hashlib.sha256(x[:50].tobytes()).hexdigest())
    return meta,dict(x=x,pd=pd,avg=avg,y=y,sustained=held,transition=around)
def inventory(base):
    base=Path(base)
    for kind,ids in [('R1',R1),('R2',R2)]:
        for i in ids:
            rev=('ce85451ff4dc' if i<4 else '8241ebccf343') if kind=='R1' else '7c5c693060fe'
            d=base/('MCP-RL-p03-'+rev)/('work/p03/IROS-'+kind)/f'parent-{i:02d}'
            p=read(d/'parent.json');j=read(d/'status.json')
            require(p['spec']['parent']==i and p['spec']['protocol']=='P03-dev-IROS-'+kind,'parent ID')
            require(len(j['rows'])==(27 if kind=='R1' else 8),'incomplete schedule')
            split='stress' if kind=='R2' else ('validation' if i in VAL else 'train')
            yield split,d,p,j['rows']
def prepare(base,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    index=[];seen={};duplicates=[]
    def split_guard(key,split):
        require(seen.setdefault(key,split)==split,'shared parent or exact history across train, validation or stress')
    for split,d,par,rows in inventory(base):
        for key in ('source','robot','observer_columns'):split_guard((key,par['stamp'][key]),split)
        split_guard(('specimen',par['spec']['specimen']),split)
        src=sha(d/'parent.json');clocks={};prior=[];chunk=[]
        for name,row in sorted(rows.items()):
            clock=row['clock_sha256']
            if split!='stress' and clock in clocks:
                duplicates.append(dict(parent=str(d),branch=name,same_as=clocks[clock],clock=clock))
                continue
            clocks[clock]=name
            try:meta,z=load_branch(d/name,par,src,row,split)
            except Exception as err:raise RuntimeError(f'{d/name}: {err}') from err
            split_guard(('observed_prefix',meta['strict_history_sha']),split)
            # Treat exact common histories only once when fitting. All evaluation trajectories retain full length.
            if split=='train':
                first=FIRST
                for old in prior:
                    n=min(len(z['x']),len(old))
                    different=np.flatnonzero(np.any(z['x'][:n]!=old[:n],axis=1))
                    # X[k-1] is the newest available observation.
                    first=max(first,int(different[0])+1 if len(different) else n)
                prior.append(z['x'])
                meta['cut_first']=min(first,meta['n'])
            chunk.append((meta,z))
        file=chunk[0][0]['parent']+'.npz'
        target=out/file
        with target.with_suffix('.tmp').open('wb') as f:
            np.savez(f,**{k:np.concatenate([z[k] for _,z in chunk]) for k in chunk[0][1]})
        target.with_suffix('.tmp').replace(target)
        digest=sha(target);offset=0
        for m,z in chunk:
            m.update(cache=file,offset=offset,cache_sha=digest)
            index.append(m);offset+=m['n']
        report(dict(stage='extract',parent=file,split=split,branches=len(chunk),ticks=offset))
    require(sum(r['split']=='stress' for r in index)==88,'R2 must cover 88 issued branches')
    save(out/'manifest.json',dict(version=VERSION,loader_sha=sha(__file__),channels=CHANNELS,
        raw_R1_branches=567,R1_duplicate_clocks=duplicates,R1_validation=VAL,
        lag_ticks=LAG,history=HISTORY,first_tick=FIRST,rows=index))
def cache_rows(cache,splits):
    cache=Path(cache);m=read(cache/'manifest.json')
    require(m['version']==VERSION and m['loader_sha']==sha(__file__),'stale data cache')
    current=None
    for row in m['rows']:
        if row['split'] not in splits:continue
        if row['cache']!=current:
            current=row['cache'];path=cache/current
            require(sha(path)==row['cache_sha'],'changed cache '+current)
            with np.load(path,allow_pickle=False) as z:arrays=dict(z)
        s=slice(row['offset'],row['offset']+row['n'])
        yield row,{k:v[s] for k,v in arrays.items()}
