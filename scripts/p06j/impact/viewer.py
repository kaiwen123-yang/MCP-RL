"""Immutable short-brake event windows, small enough to open offline."""
import subprocess,json,re
from pathlib import Path
D=Path(__file__).resolve().parents[3]/'results/terrain_memory/p06j/impact'
REMOTE=r"""
import numpy as np,json
from pathlib import Path
from p04.native_review import read,sha,packet
from p06j.audit import contacts
from p06j.impact.design import PREV,ANCHORS
out={}
for i in (5,49):
    a=ANCHORS[i]/'short_brake-later'
    b=PREV/f'P04-dev-J6I-{i:02d}/short_brake-normal'
    candidates={'base':a,'normal':b}
    for method in ('combined','tangent','blind'):
        f=Path('work/p04')/f'P04-dev-J6I-r1-{i:02d}'/('short_brake-'+method)
        if (f/'result.json').exists() and read(f/'result.json')['completed']:candidates[method]=f
    data=out[str(i)]={}
    for key,f in candidates.items():
        with np.load(f/'signals.npz') as z:raw=z['raw_fz'];m=z['material_soft'];tr=z['trace']
        r=read(f/'raw-result.json');origin,release=r['window'];offset=(release-origin)*10
        assert r['completed'] and offset==2500 and len(raw)==22500
        if key=='base':
            k,j=np.unravel_index(raw.argmax(),raw.shape)
            # Same absolute interval for all methods, starting at the original swing.
            swing=3626 if i==5 else 1378
            interval=slice(offset+5*swing,min(len(raw),offset+5*(swing+400)))
        act,=packet(f,'actuation-*.npz',['signal'])
        assert np.array_equal(act[:,27:37:3],raw.astype('f4'))
        foot=raw[:,j];sel=slice(k-300,k+301)
        peaks=np.max(raw,axis=1).reshape(-1,10).max(1)
        avg4=[np.convolve(z,np.ones(20)/20,'valid') for z in raw.T]
        evt=contacts(r,raw,read(f.parent/'parent.json')['mass'])
        changes=np.flatnonzero(m[1:,j]!=m[:-1,j])+1
        pos=int(foot[sel].argmax())+sel.start
        leg=('FL','FR','RL','RR')[j]
        if len(evt)<4 or evt[3]['confirmed_ms'] is None:continue
        data[key]=dict(signal=sha(f/'signals.npz'),record=sha(f/'raw-result.json'),peak=float(raw.max()),
            max4=float(np.max(avg4)),fourth=evt[3],lifts=len(evt),confirmations=sum(x['confirmed_ms'] is not None for x in evt),
            peak_at_ms=(int(np.argmax(raw.max(1)))+1-offset)*.2,
            peak_leg=('FL','FR','RL','RR')[int(np.unravel_index(raw.argmax(),raw.shape)[1])],
            leg=leg,focus=(int(k)+1-offset)*.2,switches=[(int(t)+1-offset)*.2 for t in changes if sel.start<=t<sel.stop],
            swing_start_ms=swing,swing_end_ms=min(4000,swing+400),swing_peak_N=float(foot[interval].max()),
            swing_impulse_Ns=float(foot[interval].sum()*.0002),swing_4ms_N=float(np.convolve(foot[interval],np.ones(20)/20,'valid').max()),
            focus_peak_N=float(foot[pos]),focus_peak_ms=(pos+1-offset)*.2,
            focus_impulse_120ms_Ns=float(foot[sel.start:sel.stop-1].sum()*.0002),
            focus_zspeed_m_s=float(act[pos-2,37+3*j+2]),at3998_m=float(tr[-1,3]-tr[250,3]),
            trace=np.round(foot[sel],3).tolist(),overview=np.round(peaks,2).tolist())
print(json.dumps(out,allow_nan=False))
"""
def main():
    cmd='cd /root/autodl-tmp/MCP-RL-p04-f29777866d3d;export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1;source scripts/autodl_d57_env.sh;export PYTHONPATH=$PWD/scripts:$PYTHONPATH;nice -n 15 python -B -'
    data=json.loads(subprocess.check_output(['ssh','-T','autodl-d57',cmd],input=REMOTE.encode()))
    for i,group in data.items():
        for name,v in group.items():print(i,name,*(round(v[k],5) for k in ('peak','max4','focus_peak_N','focus_impulse_120ms_Ns','at3998_m')))
    template=Path(__file__).with_name('trace.html.in').read_text(encoding='utf-8')
    (D/'impact.html').write_bytes(template.replace('/*__RECORDS__*/',json.dumps(data,ensure_ascii=False,separators=(',',':'))).encode())
if __name__=='__main__':main()
