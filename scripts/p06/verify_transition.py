"""Independent proof of non-intervention versus actual early intervention. No new rollouts."""
from pathlib import Path
import json,hashlib,subprocess
def fetch():
    import numpy as np
    root=Path('/root/autodl-tmp')
    read=lambda f:json.loads(f.read_bytes())
    def trace(ver,name):
        d=root/('MCP-RL-p04-'+ver)/'work/p04'/('P04-dev-'+name)
        result=d/'result.json';f=d/'signals.npz'
        r=read(result);assert r['completed']and r['success']and r['port_verified']and r['hard']['bad_ticks']==0
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['clock_sha256']
        with np.load(f)as z:arrays={k:z[k]for k in ('applied_ctrl','raw_fz','trace','material_soft')}
        assert arrays['raw_fz'].shape==(r['steps'],4) and abs(arrays['raw_fz'].max()-r['peak_force_N'])<1e-8
        idx=int(np.argmax(arrays['raw_fz'])//4)
        row={k:r[k]for k in ('ticks','steps','peak_force_N','slip_m','directed_progress_m','work_J','success','clock_sha256')}
        row.update(post_release_peak_N=float(arrays['raw_fz'][10*(r['window'][1]-r['window'][0]):].max()),source=str(d),receipt=hashlib.sha256(result.read_bytes()).hexdigest(),confirmation4_ms=r['clock_audit']['fourth']['confirmed_ms'],
                  peak_after_ms=(idx+1)*.2-2*(r['window'][1]-r['window'][0]))
        if 'adaptive'in r:row['adaptive']=r['adaptive']
        return row,arrays
    out={}
    for n in ('short_brake','hidden_hold'):
        r,a=trace('3612c374f0e4','J6-rest-49/'+n+'-later')
        t,b=trace('50cabffeebd2','J6A-49/'+n+'-transition')
        match={k:bool(np.array_equal(x,b[k]))for k,x in a.items()}
        assert all(match.values())and t['adaptive']['load_changes']==t['adaptive']['braking']==0
        out[n]=dict(base=r,transition=t,identical=match)
    out['early']={}
    for i in ['05','49']:
        for c in ['short_brake','hidden_hold']:
            x,_=trace('f29777866d3d',f'J6I-r1-{i}/{c}-blind')
            out['early'][i+'-'+c]=x
    # The first recorded active anchor. Keep distinct from the two no-action matches above.
    ref,a=trace('20933f08877e','J6-panel-05/short_brake-later')
    active,b=trace('50cabffeebd2','J6A-05/short_brake-transition')
    assert active['ticks']==ref['ticks']==2250
    for row,v in [(ref,a),(active,b)]:
        f=v['raw_fz']
        row['worst4ms_N']=float(max(np.convolve(t,np.ones(20)/20,mode='valid').max()for t in f.T))
        row['FR_3626_4000_Ns']=float(f[2500+3626*5:,1].sum()*.0002)
    assert active['adaptive']['braking']>0 and active['adaptive']['load_changes']>0
    diff=np.flatnonzero((a['applied_ctrl']!=b['applied_ctrl']).any(1))
    i=int(diff[0]);assert np.array_equal(a['raw_fz'][:10*i],b['raw_fz'][:10*i])
    out['active05_short']=dict(base=ref,transition=active,first_command_ms=2*(i-250))
    return out
if globals().get('REMOTE_RUN'):
    print(json.dumps(fetch(),allow_nan=False))
elif __name__=='__main__':
    p=Path(__file__)
    cmd="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; nice -n 16 /root/autodl-tmp/MCP-RL-p04-50cabffeebd2/work/envs/d57/bin/python -B -"
    v=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=b'REMOTE_RUN=True\n'+p.read_bytes()))
    (p.resolve().parents[2]/'results/terrain_memory/p06/landing/transition.json').write_bytes((json.dumps(v,indent=1,sort_keys=True)+'\n').encode())
    for k in ('short_brake','hidden_hold'):print(k,v[k]['identical'])
    for k,t in v['early'].items():print(k,*(round(t[c],4) for c in ('peak_force_N','slip_m','work_J','directed_progress_m','confirmation4_ms','peak_after_ms')))
