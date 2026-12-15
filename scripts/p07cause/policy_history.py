"""Replace only two measured front-thigh angles by their interpolated value three nominal gait cycles earlier."""
from policy_compare import *

def trial(logs,nets,s,w,origin):
    a=np.arange(83,103)+origin
    d=logs[s]
    assert a[-1]<=d['first'][w] and a[0]-63>=0
    x=d['obs'][a,w]
    prev=.5*(d['obs'][a-63,w]+d['obs'][a-62,w])
    xp=x.copy();xp[:,[1,4]]=prev[:,[1,4]]
    neutral=d['q0'][0,7:];b=d['bias'][a,w]
    m=nets[s]
    u=target(forward(m,x),neutral,b)
    v=target(forward(m,xp),neutral,b)
    assert abs(u-d['ctrl'][a,w]).max()<2e-5
    oldfx=.5*(foot(d['ctrl'][a-63,w])[0]+foot(d['ctrl'][a-62,w])[0])
    h=foot(u)[0];g=foot(v)[0]
    uth=u.copy();uth[:,[1,4]]=v[:,[1,4]]
    ucf=u.copy();ucf[:,[2,5]]=v[:,[2,5]]
    a1=foot(uth)[0];a2=foot(ucf)[0]
    delta_thigh=.5*((a1-h)+(g-a2))
    delta_calf=.5*((a2-h)+(g-a1))
    return {k:float(y.mean())for k,y in dict(
        input_rad=(xp-x)[:,[1,4]],thigh_rad=(v-u)[:,[1,4]],calf_rad=(v-u)[:,[2,5]],
        dx_mm=(g-h)[:,:2],thigh_dx_mm=delta_thigh[:,:2],calf_dx_mm=delta_calf[:,:2],
        original_drift_mm=(h-oldfx)[:,:2],replaced_drift_mm=(g-oldfx)[:,:2]).items()}

def main():
    nowrite()
    nets=[model(s)[0]for s in SEEDS]
    out=[]
    for p in PANELS:
        data=[dict(np.load(OUT/f'in-{s}-{p}.npz'))for s in SEEDS]
        use={}
        for r in cases(data,'fall',p):
            for s in [r['si']]+r['passes']:
                key=(s,r['wi'])
                if key not in use:
                    use[key]=trial(data,nets,s,r['wi'],r['origin'])
            f=use[(r['si'],r['wi'])]
            ref=[use[(s,r['wi'])]for s in r['passes']]
            a=dict(id=r['id'],seed=r['seed'],world=r['world'],pass_seeds=r['pass_seeds'])
            for k,x in f.items():
                y=float(np.median([d[k]for d in ref]))
                for suf,v in [('F',x),('S',y),('D',x-y)]:a[k+'_'+suf]=round(v,8)
            out.append(a)
    assert len(out)==367
    writecsv('history-thigh.csv',out)
    for seed in [None,7911,7913,7914]:
        sub=[r for r in out if not seed or r['seed']==seed]
        print(seed,len(sub))
        for k in f:
            if seed and k not in ('input_rad','calf_rad','dx_mm'):continue
            print(k,[(round(float(np.median([r[k+'_'+s]for r in sub])),5),sum(r[k+'_'+s]>0 for r in sub)) for s in ['F','S','D']])
if __name__=='__main__':main()
