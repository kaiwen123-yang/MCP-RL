"""Read-only R2 hold, controller permission and MPC plan alignment. Run locally."""
import sys,subprocess,json,io,hashlib,datetime
from pathlib import Path
def sha(v):return hashlib.sha256(v).hexdigest()
if not globals().get('server'):
    src=Path(__file__).read_bytes()
    sh='cd /root/autodl-tmp && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && nice -n 16 MCP-RL-p03-7c5c693060fe/work/envs/d57/bin/python -B -'
    x=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',sh],input=b'server=True\n'+src,stdout=subprocess.PIPE,check=True)
    rows=json.loads(x.stdout)
    rows['script']=sha(src)
    Path(__file__).with_name('horizon_rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(rows['capture'],len(rows['rows']),'branches')
    sys.exit()

import numpy as np
def read(p):return json.loads(p.read_bytes())
root=Path('MCP-RL-p03-7c5c693060fe')
out=dict(capture=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'),rows=[],
         relative_to_release_ms=[-800,-400],future_ms=[75,100],physical_samples=126)
for p in sorted((root/'work/p03/IROS-R2').glob('parent-*/long-*/result.json')):
    r=read(p);f=p.parent; parent=read(f.parent/'parent.json')
    sp=parent['spec'];o=parent['stamp']['ticks']
    src=Path('MCP-RL-w59/results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59/episodes')/('w59-b3-'+sp['case'].lower()+'-original-e30-a01-resolved.json')
    cfg=read(src)['r12_configuration']['w54_f']['mpc']
    assert cfg['dt_s']==.025 and cfg['intervals']==14 and cfg['replan_s']==.02
    blob=(f/'signals.npz').read_bytes()
    assert sha(blob)==r['clock_sha256']
    with np.load(io.BytesIO(blob)) as z:tr=z['trace'];fz=z['raw_fz'];omega=z['omega_world']
    a,b=r['window']
    assert b-a==750 and tr[0,0]==o
    fields=['time','contact','planned_force']
    arrays=[];h=hashlib.sha256()
    for npz in sorted((f/'w55-f').glob('w62-horizons-*.npz')):
        data=npz.read_bytes();h.update(data)
        with np.load(io.BytesIO(data)) as z:arrays.append([z[k] for k in fields])
    ts,ct,force=map(np.concatenate,zip(*arrays))
    tic=np.rint(ts*500).astype(int)
    assert np.max(abs(ts*500-tic))<1.e-5
    mask=(tic>=b-400)&(tic<b-200)
    times=tic[mask];future=ct[mask];fz3=force[mask][:,3,:,2]
    assert len(times)==20 and np.all(np.diff(times)==10)
    patterns,counts=np.unique(future.sum(2),axis=0,return_counts=True)
    q=dict(parent=sp['parent'],route=sp['route'],arm=r['arm'],sha_horizons=h.hexdigest(),sha_signals=sha(blob),
           sha_settings=sha(src.read_bytes()),n=len(times),patterns=[dict(contact_count=row.tolist(),n=int(n)) for row,n in zip(patterns,counts)],
           first_relative_ms=2*int(times[0]-b),last_relative_ms=2*int(times[-1]-b),
           all_blocked=bool(np.all(tr[times-o,1])),none_bound=bool(np.all(tr[times-o,15]==0)),
           later_two=0,now4later2=0,all4_measured_10BW=0,min_actual_N=None,max_abs_planned_N=None,mean_pair_error_N=None)
    # Hypothetical cuts on the undisturbed hold only. These are not new releases.
    u=a-o;v=b-o
    xy=np.linalg.norm(tr[u:v,6:8],axis=1)<=.05
    angle=np.linalg.norm(omega[u:v],axis=1)<=.35
    four=fz[10*u:10*v].reshape(-1,10,4).min(axis=(1,2))>=.1*parent['mass']*9.81
    q['hold']={}
    for name,m in [('xy',xy),('xyw',xy&angle),('xywf',xy&angle&four)]:
        allowed=np.convolve(m.astype(int),np.ones(100,int),'valid')==100
        idx=np.flatnonzero(np.diff(np.r_[False,allowed,False].astype(int))).reshape(-1,2)
        q['hold'][name]=[[int((i+100)*2),int((j+99)*2)] for i,j in idx]
    lows=[];highs=[];errors=[]
    for when,c,v in zip(times,future,fz3):
        assert when*2+100 < b*2
        idx=(when-o)*10
        measured=fz[idx+374:idx+500]
        assert measured.shape==(126,4)
        q['all4_measured_10BW']+=int(np.all(measured>=.10*parent['mass']*9.81))
        outfeet=~c[3]
        if outfeet.sum()!=2:continue
        q['later_two']+=1
        q['now4later2']+=int(np.all(c[0]))
        lows.append(measured[:,outfeet].min())
        highs.append(np.max(abs(v[outfeet])))
        errors.append(np.mean(abs(measured[:,outfeet]-v[outfeet])))
    if lows:q.update(min_actual_N=float(min(lows)),max_abs_planned_N=float(max(highs)),mean_pair_error_N=float(np.mean(errors)))
    out['rows'].append(q)
print(json.dumps(out,allow_nan=False))
