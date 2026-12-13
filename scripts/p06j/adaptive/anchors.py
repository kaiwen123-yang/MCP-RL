"""Finite, read-only D57 audit. All statistics are from physical substeps, not neural labels."""
from pathlib import Path
import json,subprocess
D=Path(__file__).resolve().parents[3]/'results/terrain_memory/p06j/adaptive'
CODE=r"""
from pathlib import Path
import json,numpy as np
from p06j.adaptive import design as d,measure
from p04.native_review import sha,read,packet
from p04.closed_audit import native
result={}
for i,root in d.ANCHORS.items():
    xdr=d.FIXED/f'P04-dev-J6I-r1-{i:02d}'
    z=d.ROOT/'MCP-RL-p04-50cabffeebd2/work/p04'/d.name(i)
    # The 05 and 49 live trees belong to the original registration.
    assert read(xdr/'parent.json')['stamp']==read(root/'parent.json')['stamp']==read(z/'parent.json')['stamp']
    for card in d.CARDS:
        paths={'base':root/(card+'-later'),'fixed':xdr/(card+'-combined'),'early_fixed':xdr/(card+'-blind')}
        for variant in ('transition','continuous','no_transfer','no_brake','no_cost','no_network_gain'):
            t=z/(card+'-'+variant)
            if (t/'result.json').is_file():paths[variant]=t
        extra=d.ROOT/'MCP-RL-p04-b250c5a01e46/work/p04'/f'P04-dev-J6A-early-{i:02d}'/(card+'-early')
        if (extra/'result.json').exists():paths['early']=extra
        records=result[str(i)+'-'+card]={}
        for method,f in paths.items():
            r=read(f/'result.json');p=measure.profile(f)
            a,b=r['window'];off=(b-a)*10
            act,=packet(f,'actuation-*.npz',['signal'])
            with np.load(f/'trajectory.npz')as t:mask=t['control'][:,106:110].astype(bool)
            flags=(mask[:-1]&~mask[1:]).any(1)
            rising=(~mask[:-1]&mask[1:]).any(1)
            ex=[int((k+1+a-b)*2)for k in np.flatnonzero(flags)if k+1+a>=b]
            en=[int((k+1+a-b)*2)for k in np.flatnonzero(rising)if k+1+a>=b]
            work=float(np.abs(act[:,1:13].astype(float)*act[:,13:25]).sum()*.0002)
            assert abs(work-r['work_J'])<.001
            info=dict(exits_ms=ex,entries_ms=en,work_rebuilt_J=work,energy_error_J=work-r['work_J'])
            if (f/'adaptive.npz').is_file() and r['completed']:
                info['replayed']=measure.confirm(f)
                with np.load(f/'adaptive.npz')as q:proof=q['proof'];g=q['ground'];caps=q['caps'];brake=q['decel']
                with np.load(f/'feedback.npz')as q:v=q['median'][:len(g)]
                bw=9.81*read(f.parent/'parent.json')['mass']
                # Independent 5 kHz actuation work and 500 Hz predicted excess from prior packets.
                w=np.abs(act[:,1:13].astype(float)*act[:,13:25]).sum(1).reshape(-1,10).sum(1)*.0002
                j=np.maximum(v-.65*bw,0.).sum(1)*.002
                assert len(w)==len(j)
                sums=lambda y:np.convolve(y,np.ones(30),'full')[:len(y)]
                err_w=float(abs(sums(np.r_[0.,w[:-1]])-g[:,7]).max())
                err_f=float(abs(sums(j)-g[:,9]).max())
                assert err_w<1.e-4 and err_f<1.e-4
                info.update(cost_work_max_error_J=err_w,cost_est_impulse_max_error_Ns=err_f,
                   gain_min=proof[:,11:14].min(0).tolist() if len(proof) else None,
                   gain_max=proof[:,11:14].max(0).tolist() if len(proof) else None,
                   load_start_ms=None if not len(caps) else int(2*(caps[0,0]-b)),
                   brake_start_ms=None if r['impact']['first_brake_tick'] is None else int(2*(r['impact']['first_brake_tick']-b)))
            records[method]=dict(measurements=p,audit=info)
print(json.dumps(result,default=native,allow_nan=False))
"""
if __name__=='__main__':
    cmd='cd /root/autodl-tmp/MCP-RL-p04-b250c5a01e46;export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1;source scripts/autodl_d57_env.sh;export PYTHONPATH=$PWD/scripts:$PYTHONPATH;nice -n 15 python -B -'
    data=json.loads(subprocess.check_output(['ssh','-T','autodl-d57',cmd],input=CODE.encode()))
    (D/'anchors.json').write_bytes((json.dumps(data,indent=1,sort_keys=True)+'\n').encode())
    for k,group in data.items():
        print(k)
        for tag,row in group.items():
            x=row['measurements']
            print(tag,*(round(x[y],4) if x.get(y)!=None else None for y in ('peak_N','max_4ms_Ns','max_20ms_Ns','impulse_Ns','work_J','slip_m','directed_progress_m','post_work_per_m')))
