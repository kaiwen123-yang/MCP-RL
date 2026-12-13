"""Read-only, independent impact audit. Use --fetch on the configured PC. No physics or policy updates.
Windows are exploratory. One anchor and its variants share the same pre-intervention source.
"""
from pathlib import Path
import hashlib,json,csv,sys,subprocess
if not globals().get('REMOTE_RUN'):OUT=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06/landing'
def analyze():
    import numpy as np
    root=Path('/root/autodl-tmp')
    read=lambda f:json.loads(f.read_bytes())
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    names=('FL','FR','RL','RR')
    funcs={'05':'20933f08877e','49':'3612c374f0e4','81':'f29777866d3d'}
    loads=[];spans=[];proofs=[];phase=[];matched=[];skipped=[]
    def first(ids):
        return int(ids[0]) if len(ids)else None
    def raw(folder):
        p=folder/'result.json';r=read(p);start,end=r['window']
        assert r['completed'] and r['port_verified'] and not r['hard']['bad_ticks']
        assert sha(folder/'signals.npz')==r['clock_sha256']
        with np.load(folder/'signals.npz')as h:f=h['raw_fz'];u=h['applied_ctrl'];xyz=h['trace']
        with np.load(folder/'trajectory.npz')as h:
            assert 'material_mask4'in str(h['fields'])
            soft=h['control'][:,106:110].astype(bool)
        stream=[];dig={}
        for g in sorted(folder.glob('actuation-*.npz')):
            with np.load(g)as h:
                assert str(h['fields'])=='time_s,qvel_j12,applied_tau12,grf12,foot_v12'
                stream.append(h['signal'].astype(np.float64))
            dig[g.name]=sha(g)
        a=np.concatenate(stream);n=len(a);release=10*(end-start)
        assert n==len(f)==r['steps']==release+20000 and u.shape==(n//10,12)
        assert np.array_equal(f.astype('f'),a[:,27:37:3])
        assert np.array_equal(np.rint(a[:,0]*5000).astype(int),10*start+np.arange(1,n+1))
        power=a[:,1:13]*a[:,13:25]
        work=np.abs(power).sum(1)*.0002
        tang=a[:,25:37].reshape(-1,4,3)[:,:,:2]
        speed=np.linalg.norm(a[:,37:49].reshape(-1,4,3)[:,:,:2],axis=2)
        slip=((f>1.)*speed)*.0002
        assert abs(work.sum()-r['work_J'])<.0002
        stamps=np.arange(1,n+1)-release
        peak=int(f.max(1).argmax());foot=int(f[peak].argmax())
        physical=dict(result_sha=sha(p),signals_sha=sha(folder/'signals.npz'),trajectory_sha=sha(folder/'trajectory.npz'),
                      source=str(folder),actuation=dig)
        return locals()
    def roll(x,k):
        total=np.cumsum(np.vstack((np.zeros((1,4)),x)),0)
        return (total[k:]-total[:-k])/k
    def compute(parent,card,arm,d,ref):
        r=d['r'];f=d['f'];release=d['release'];stamp=d['stamps']
        anchor=ref['peak'];foot=ref['foot'];t0=ref['stamps'][anchor]
        j=d['peak'];l=d['foot'];h=r['clock_audit']['fourth']
        k=dict(parent=parent,card=card,arm=arm)
        cut=d['n']//10;onset=None;cmd=None;lag=None;changed=None;previous=None;same_leg=None;edit_leg=None
        if arm!='base':
            onset=r['impact']['first_tick']
            cut=onset-d['start'] if onset is not None else len(d['u'])
            assert (ref['start'],ref['end'])==(d['start'],d['end'])
            assert np.array_equal(ref['u'][:cut],d['u'][:cut]) and np.array_equal(ref['f'][:10*cut],f[:10*cut])
            assert np.array_equal(ref['xyz'][:cut],d['xyz'][:cut]) and np.array_equal(ref['soft'][:cut],d['soft'][:cut])
            a=first(np.flatnonzero((d['u']!=ref['u']).any(1)))
            b=first(np.flatnonzero((f!=ref['f']).any(1)))
            if a is not None:cmd=2*a-release/5
            if b is not None:lag=(b+1-release)/5
            if onset is not None:
                assert sha(d['folder']/'impact.npz')==r['impact']['evidence']
                with np.load(d['folder']/'impact.npz')as z:edits=z['edits']
                assert int(edits[0,0])==onset
                leg=int(edits[0,1]);edit_leg=names[leg]
                flags=ref['soft']
                # Strictly earlier observed transition. Do not condition on resulting motion.
                ex=flags[:-1]&~flags[1:]
                ticks=np.arange(1,len(flags))
                fresh=(ticks>=release//10)&(ticks<cut)
                last=np.flatnonzero(fresh&ex.any(1));same=np.flatnonzero(fresh&ex[:,leg])
                if len(last):previous=2*(cut-1-int(last[-1]))
                if len(same):same_leg=2*(cut-1-int(same[-1]))
                changed=2*cut-release/5
        proofs.append(dict(k,**d['physical'],prefix_ticks=cut))
        v=dict(k,success=r['success'],first_edit_ms=changed,first_edited_foot=edit_leg,
            prior_exit_gap_ms=previous,prior_exit_same_foot_gap_ms=same_leg,cmd_first_ms=cmd,fz_first_ms=lag,
            confirm4_ms=h['confirmed_ms'],lifts=r['post_lifts'],peak_foot=names[l],peak_ms=float(stamp[j])/5,
            peak_N=float(f[j,l]),peak_before_edit=bool(j<10*cut)if changed is not None else None,
            above400_ms=float((f.max(1)>400.).sum())/5,work_J=float(d['work'].sum()),
            motor_positive_J=float(np.maximum(d['power'],0).sum())*.0002,
            motor_negative_abs_J=float((-np.minimum(d['power'],0)).sum())*.0002,
            recorded_slip_mm=r['slip_m']*1000.,loaded_path_mm=float(d['slip'].sum()*1000),
            progress_m=r['directed_progress_m'],work_per_m=float(d['work'].sum())/r['directed_progress_m'],
            post_total_Fz_Ns=float(f[release:].sum()*.0002),post_abs_shear_Ns=float(np.linalg.norm(d['tang'][release:],axis=2).sum()*.0002))
        for ms in (1,4,10,20,40):
            q=roll(f,ms*5)
            v[f'worst_{ms}ms_avg_N']=float(q.max())
            v[f'worst_{ms}ms_impulse_Ns']=float(q.max()*ms/1000)
        loads.append(v)
        for ms in (4,10,20,40,80,160):
            # Half-open, centered on the BASELINE peak. Same leg, physical time and sample count.
            left=anchor-int(ms*2.5);right=left+ms*5
            if left<0 or right>len(f):continue
            w=f[left:right,foot]
            spans.append(dict(k,foot=names[foot],anchor_ms=float(t0)/5,duration_ms=ms,normal_Ns=float(w.sum())*.0002,
                       shear_abs_Ns=float(np.linalg.norm(d['tang'][left:right,foot],axis=1).sum())*.0002,
                       local_peak_N=float(w.max()),loaded_path_mm=float(d['slip'][left:right,foot].sum())*1000.))
        # A fixed cutoff at the end of the observation, not a moving second peak.
        if parent=='05'and card=='short_brake':
            win=(stamp>3626*5)&(stamp<=4000*5)
            matched.append(dict(k,foot='FR',start_ms=3626,end_ms=4000,
                               peak_N=float(f[win,1].max()),impulse_Ns=float(f[win,1].sum())*.0002))
        for lo,hi in ((0,1500),(1500,2500),(2500,3500),(3500,4000)):
            mask=(stamp>lo*5)&(stamp<=hi*5)
            phase.append(dict(k,from_ms=lo,to_ms=hi,work_J=float(d['work'][mask].sum()),
               path_above1N_mm=float(1000*d['slip'][mask].sum()),normal_Ns=float(f[mask].sum()*.0002),
               abs_shear_Ns=float(np.linalg.norm(d['tang'][mask],axis=2).sum()*.0002),peak_N=float(f[mask].max())))
    for parent,ver in funcs.items():
        label={'05':'panel-05','49':'rest-49','81':'r1-81'}[parent]
        folder=root/('MCP-RL-p04-'+ver)/'work/p04'/('P04-dev-'+('J6I-' if parent=='81' else 'J6-')+label)
        treatment=root/'MCP-RL-p04-f29777866d3d/work/p04'/('P04-dev-J6I-r1-'+parent)
        for card in ('short_brake','hidden_hold'):
            a=folder/(card+('-base'if parent=='81' else'-later'))
            if not (a/'result.json').exists():continue
            ref=raw(a);compute(parent,card,'base',ref,ref)
            for arm in ('normal','tangent','combined','blind'):
                p=treatment/(card+'-'+arm)
                if not any(t['source']==str(p) for t in PIN['proofs']):continue
                if not (p/'result.json').exists():
                    skipped.append([parent,card,arm,'no official result in this revision']);continue
                t=read(p/'result.json')
                if not (t['completed']and t['port_verified']and not t['hard']['bad_ticks']):
                    skipped.append([parent,card,arm,'not eligible for full-window comparisons']);continue
                compute(parent,card,arm,raw(p),ref)
    assert proofs==PIN['proofs'] and not skipped, 'incomplete or changed audit input'
    return dict(rows=loads,windows=spans,segments=phase,matched=matched,proofs=proofs,excluded=PIN['excluded'])

if globals().get('REMOTE_RUN'):
    print(json.dumps(analyze(),allow_nan=False))
elif __name__=='__main__'and '--fetch'in sys.argv:
    cmd="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; nice -n 16 /root/autodl-tmp/MCP-RL-p04-f29777866d3d/work/envs/d57/bin/python -B -"
    pin=json.loads((OUT/'proofs.json').read_bytes())
    code=b'REMOTE_RUN=True\nPIN='+repr(pin).encode()+b'\n'+Path(__file__).read_bytes()
    result=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=code))
    OUT.mkdir(exist_ok=True,parents=True)
    for label in ('rows','windows','segments','matched'):
        with (OUT/(label+'.csv')).open('w',encoding='utf8',newline='')as f:
            data=result.pop(label);w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            w.writeheader();w.writerows(data)
    (OUT/'proofs.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=1)+'\n').encode())
    print(len(result['proofs']),'verified records')
