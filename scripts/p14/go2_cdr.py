"""Read only the five fixed schemas in Zenodo 19336009 indoor Go2 CDR streams."""
import sqlite3,struct,zipfile,tempfile,shutil
from pathlib import Path
import numpy as np
from .common import check
from .gait_metrics import measure,SIZE
from scipy.spatial.transform import Rotation
SCHEMAS=[
 ('/vicon/unitree_go2/unitree_go2','vicon_receiver/msg/Position',80),
 ('/joint_states','interfaces/msg/JointState',420),
 ('/imu_measurement','sensor_msgs/msg/Imu',324),
 ('/contact_state','interfaces/msg/ContactState',52),
 ('/gait_state','interfaces/msg/GaitState',120)]
def decode(data,kind):
    n=SCHEMAS[kind][2]
    a=np.frombuffer(data,dtype='u1').reshape(-1,n)
    check(np.all(a[:,:4]==[0,1,0,0]),'little-endian CDR')
    def vec(offset,width,ty='<f8'):
        return np.ndarray((len(a),width),dtype=ty,buffer=data,offset=4+offset,strides=(n,np.dtype(ty).itemsize)).astype('f8')
    if kind==0:
        check(np.all(a[:,36:47]==np.frombuffer(b'unitree_go2','u1')),'Vicon segment')
        return vec(0,7,'<f4')
    if kind==1:
        check(np.all(vec(8,1,'<u4')==14),'joint header')
        return vec(32,36)
    if kind==2:
        check(np.all(vec(8,1,'<u4')==10),'IMU header')
        return np.c_[vec(0+24,4),vec(24+13*8,3),vec(24+25*8,3)]
    if kind==3:
        check(np.all(vec(8,1,'<u4')==1),'contact header')
        return vec(16,4)
    check(kind==4 and np.all(a[:,76:80]<=1),'planned contacts')
    return np.c_[vec(0,5),vec(72,4,'u1'),vec(80,4),vec(112,1,'u1')]
def read_all(db):
    con=sqlite3.connect(f'file:{db.resolve()}?mode=ro&immutable=1',uri=True)
    try:
        con.execute('PRAGMA trusted_schema=OFF')
        con.execute('PRAGMA query_only=ON')
        tx={n:(i,t,f)for i,n,t,f in con.execute('SELECT id,name,type,serialization_format FROM topics')}
        bag=[]
        for j,(name,ty,size)in enumerate(SCHEMAS):
            i,msg,encoding=tx[name];check(ty==msg and encoding=='cdr','type '+name)
            q=con.execute('select timestamp,data from messages where topic_id=? order by timestamp',(i,))
            ts=[];values=[]
            while r:=q.fetchmany(8192):
                t,v=zip(*r);ts.append(np.asarray(t,dtype='i8'))
                check(all(len(b)==size for b in v),'length '+name)
                values.append(decode(b''.join(v),j))
            t=np.concatenate(ts);v=np.concatenate(values)
            check(np.all(np.diff(t)>=0)and len(t)>500 and len(t)==len(v),'time')
            bag.append((t,v))
    finally:con.close()
    return bag
def nearest(t,grid):
    i=np.clip(np.searchsorted(t,grid),1,len(t)-1)
    k=i-((grid-t[i-1])<=(t[i]-grid))
    return k,np.abs(grid-t[k])*1.e-6
def quant(x):return np.quantile(x,[.01,.5,.99,1]).tolist()
def summarize(bag):
    origin=max(t[0] for t,_ in bag);end=min(t[-1]for t,_ in bag)
    grid=np.arange(origin,end,10_000_000,dtype='i8')
    packed=[];meta={};good=np.ones(len(grid),bool)
    for (name,_,_),(t,original),gap in zip(SCHEMAS,bag,(25.,5.,5.,5.,20.)):
        k,dist=nearest(t,grid);val=original[k]
        ok=(dist<=gap)&np.isfinite(val).all(1)
        if name.startswith('/vicon'):
            ok&=(np.abs(np.linalg.norm(val[:,3:7],axis=1)-1)<.02)&(val[:,2]>50)&(val[:,2]<800)
        meta[name]=dict(n=len(t),t0_s=float((t[0]-origin)*1.e-9),duration_s=float((t[-1]-t[0])*1.e-9),
                        dt_ms=quant(np.diff(t)*1.e-6),distance_ms=quant(dist),bad_grid=int(sum(~ok)))
        good&=ok;packed.append(val)
    v,j,imu,c,g=packed
    norm=np.linalg.norm(v[:,3:7],axis=1)
    stride=np.linalg.norm(np.diff(v[:,:3],axis=0),axis=1)>80.
    good[1:]&=~stride;good[:-1]&=~stride
    check(good.sum()>SIZE and np.all((g[good,5:9]==0)|(g[good,5:9]==1)),'usable Go2')
    base,high=np.quantile(c[good],[.05,.95],axis=0)
    levels=[base+r*(high-base)for r in (.15,.25,.35)]
    out=[];missing=[]
    for st in range(0,len(grid)-SIZE+1,SIZE):
        sl=slice(st,st+SIZE)
        if not np.all(good[sl]):
            missing.append(dict(start=st*.01,bad=int(sum(~good[sl]))));continue
        a=measure(v[sl,:2]*.001,v[sl,2]*.001,v[sl,3:7],j[sl,:12],j[sl,12:24],imu[sl,4:7],c[sl],g[sl,5:9].astype(bool),levels)
        a.update(start=st*.01,period_s=float(np.median(g[sl,0])),commanded_duty=float(np.mean(g[sl,1:5])),
          estimator_angular_reference=float(imu[sl,6].mean()),gait_code=int(np.median(g[sl,13])),
          acc_abs_p95=float(np.quantile(np.linalg.norm(imu[sl,7:10],axis=1),.95)),
          torque_channel_abs_p95=float(np.quantile(np.abs(j[sl,24:36]),.95)))
        out.append(a)
    # Reduced commands are *achieved* velocities for task-distribution auditing only.
    check(len(out)+len(missing)==len(grid)//SIZE,'every 2s')
    return dict(meta=meta,seconds=float(len(grid)*.01),n_grid=len(grid),usable=int(good.sum()),
        gyro_mocap_error=float(np.median([abs(a['yaw_rate']-a['estimator_angular_reference'])for a in out]))if out else None,
        contact_q05=base.tolist(),contact_q95=high.tolist(),proxy_span_ok=bool(np.min(high-base)>8.),
        threshold=levels[1].tolist(),invalid_intervals=missing,remainder_s=(len(grid)%SIZE)*.01,windows=out)
def read_trial(path,k,scratch,handler=summarize):
    with zipfile.ZipFile(path)as z:
        member,=[a for a in z.infolist()if a.filename.startswith(f'indoors/{k:02}_')and a.filename.endswith('.db3')]
        with tempfile.TemporaryDirectory(dir=scratch,prefix='read-db-')as d:
            f=Path(d)/'data.db3'
            with f.open('xb')as sink,z.open(member)as b:shutil.copyfileobj(b,sink,2**21)
            check(f.stat().st_size==member.file_size,'full DB')
            a=handler(read_all(f))
            return dict(path=member.filename,bytes=member.file_size,crc32=member.CRC,**a)
