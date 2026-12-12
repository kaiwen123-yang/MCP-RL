"""Direct R3 prefix, real command, work and force review. Only trajectory reads on D57."""
import json,subprocess,sys,datetime,hashlib
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
if not globals().get('server'):
    src=Path(__file__).read_bytes()
    sh='cd /root/autodl-tmp && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && nice -n 16 MCP-RL-p03-7c5c693060fe/work/envs/d57/bin/python -B -'
    d=json.loads(subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',sh],input=b'server=True\n'+src,stdout=subprocess.PIPE,check=True).stdout)
    d['script']=sha(src)
    Path(__file__).with_name('R3前缀与后缀复算.json').write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
    for p in d['groups']:
        print(p['parent'],p['fields'],p['third_lift_ms'],[(x['arm'],x['first_applied_difference_ms'],x['third_touches_ms'],x['third_load_ms'],x['suffix_lifts'],x['suffix_unbound'],x['terminal_ms']) for x in p['suffixes']])
    sys.exit()
import numpy as np
def read(p):return json.loads(p.read_bytes())
def packet(p,key):
    with np.load(p) as z:return z[key]
def series(p,glob,key):return np.concatenate([packet(k,key) for k in sorted(p.glob(glob))])
def confirm(mask,n):
    cs=np.r_[0,np.cumsum(mask,dtype=int)]
    v=np.flatnonzero(cs[n:]-cs[:-n]==n)
    return None if not v.size else int(v[0]+n-1)
def norm(x):return np.linalg.norm(x,axis=1)
out=dict(time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'),groups=[])
for i in (12,18):
    root=Path('MCP-RL-p03-4743dd0447db/work/p03/IROS-R3')/f'parent-{i:02d}'
    prior=Path('MCP-RL-p03-8241ebccf343/work/p03/IROS-R1')/root.name
    s=root/'quick-clock';old=prior/'quick-clock';p=read(root/'parent.json')
    sources=[prior/'parent.json',old/'result.json',old/'trajectory.npz',old/'signals.npz']
    assert [sha(f.read_bytes()) for f in sources]==p['original_digests']
    o=p['original']['ticks'];b=p['proof']['window'][1];cut=p['cut']['ticks'];n=cut-o
    assert cut-b==400
    bw=read(prior/'parent.json')['mass']*9.81
    old_tr=packet(old/'trajectory.npz','control')[:,:-1]
    original=dict(mapped=series(old/'w55-f','control-*.npz','mapped_u'),traj=old_tr)
    with np.load(old/'signals.npz') as z:
        for k in ('trace','gate','measured','raw_fz'):original[k]=z[k]
    with np.load(s/'prefix.npz') as z:prefix={k:z[k] for k in z.files}
    assert len(prefix)==len(original)==6
    for k,v in prefix.items():
        ref=original[k][:(10*n if k=='raw_fz' else n)]
        assert np.array_equal(ref,v,equal_nan=True)
        assert sha(v.tobytes())==p['proof']['checks'][k]['actual_sha256']
    group=dict(parent=i,path=str(root),original_digests=p['original_digests'],fields=list(prefix),prefix_sha=sha((s/'prefix.npz').read_bytes()),suffixes=[])
    out['groups'].append(group)
    for arm in ('slow','yaw','reserve'):
        folder=root/arm;x=read(folder/'result.json')
        assert sha((folder/'signals.npz').read_bytes())==x['clock_sha256']
        with np.load(folder/'signals.npz') as z:
            assert z['cut_index'].item()==n
            fz=z['raw_fz'];tr=z['trace']
            for k in ('trace','gate','measured','raw_fz'):
                assert np.array_equal(z[k][:len(prefix[k])],prefix[k],equal_nan=True)
        assert len(fz)==10*n+x['steps']
        y=packet(folder/'trajectory.npz','control')
        emp=np.vstack([packet(s/'trajectory.npz','control'),y])
        act=np.vstack([series(s,'actuation-*.npz','signal'),series(folder,'actuation-*.npz','signal')]).astype(float)
        assert len(act)==len(fz) and np.array_equal(act[:,27:37:3],fz.astype('f4'))
        assert np.max(abs(act[:,0]*5000-o*10-np.arange(1,len(fz)+1)))<.1
        work=np.sum(abs(act[:,1:13]*act[:,13:25]),axis=1)/5000
        assert abs(work.sum()-x['work_J'])<1e-4
        m=min(len(emp),len(old_tr))
        change=np.flatnonzero(np.max(abs(emp[:m,38:50]-old_tr[:m,38:50]),axis=1)>1.e-9)
        diff=2*(int(change[0])+o-b)
        assert diff==x['changes']['applied']['first_above_1e_minus_9_ms']
        events=[]
        for f in (s,folder):events.extend([json.loads(l) for l in (f/'w55-f/contact-events.jsonl').read_bytes().splitlines() if l])
        swings=[e for e in events if e['kind']=='liftoff_committed' and round(e['time_s']*500)>=b]
        touches={e['target_event_id']:round(e['time_s']*5000) for e in events if e['kind']=='actual_touchdown'}
        issued=[d for d in read(folder/'b0-decisions.json') if round(d['time_s']*500)>=b]
        moves=read(folder/'b0-swings.json')
        assert [e['target_event_ids'] for e in swings]==[e['target_event_ids'] for e in x['contacts'] if e['kind']=='liftoff_committed' and round(e['time_s']*500)>=b]
        prior_at=b-1;missing=[];records=[]
        for j,e in enumerate(swings):
            at=round(e['time_s']*500);pair=[('FL','FR','RL','RR').index(tag) for tag in e['legs']]
            c=[r for r in issued if prior_at<round(r['time_s']*500)<=at]
            modes=[r['mode'] for r in moves if round(r['time_s']*500)==at]
            assert len(modes)==2 and all((v is None)==(not c) for v in modes)
            if len(c)!=1 or set(c[0]['pair'])!=set(pair) or at-round(c[0]['time_s']*500)<35:missing.append(2*(at-b))
            prior_at=at
            arrivals=[touches.get(k) for k in e['target_event_ids']]
            load=None
            if None not in arrivals:
                lo=max(arrivals)-o*10
                hi=round(swings[j+2]['time_s']*5000)-o*10-1 if j+2<len(swings) else len(fz)
                pos=confirm((fz[lo-1:hi][:,pair]>=.1*bw).all(1),201)
                if pos is not None:load=(lo+pos-(b-o)*10)/5.
            records.append(dict(legs=e['legs'],lift_ms=2*(at-b),touches_ms=[(q-b*10)/5. if q else None for q in arrivals],load_ms=load))
        third=records[2]
        assert third['lift_ms']<800 and min(third['touches_ms'])>800
        assert sum(v['lift_ms']>=800 for v in records)==x['post_cut_lifts']
        group['third_lift_ms']=third['lift_ms']
        tail=fz[10*n:]
        low=(tail>=1.).sum(1)<2
        idx=np.flatnonzero(np.diff(np.r_[False,low,False].astype(int))).reshape(-1,2)
        first_lost=confirm(low,21)
        longest=max((int(j-i-1) for i,j in idx),default=0)/5.
        peak_idx,peak_leg=np.unravel_index(tail.argmax(),tail.shape)
        group['suffixes'].append(dict(arm=arm,result_hash=sha((folder/'result.json').read_bytes()),signal_hash=x['clock_sha256'],
           first_applied_difference_ms=diff,third_touches_ms=third['touches_ms'],third_load_ms=third['load_ms'],
           terminal_ms=(len(fz)-(b-o)*10)/5.,suffix_unbound=missing,suffix_lifts=x['post_cut_lifts'],
           prefix_J=float(work[:10*n].sum()),after_cut_J=float(work[10*n:].sum()),after_cut_move=x['after_cut_progress_m'],
           after_cut_max_N=float(tail.max()),peak_at_ms=800+(int(peak_idx)+1)/5.,peak_leg=int(peak_leg),
           first_under_two_4ms=None if first_lost is None else 800+(first_lost+1)/5.,max_under_two_1N_ms=longest,
           min_base_m=float(tr[n:,5].min()),max_vxy_mps=float(norm(tr[n:,6:8]).max()),records=records))
print(json.dumps(out,allow_nan=False))
