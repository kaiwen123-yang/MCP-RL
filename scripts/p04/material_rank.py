"""Recover B09 ranking from sealed outputs, no new material integrations."""
from p04.material_pulses import *
PIN={
'load.csv':'72737f36a8c8d56d62f2747ca99fb1a84eee626e6596fc199f5a3b14ba277901',
'metrology.json':'46ace6e6568a616312f75d4a82f9134d989afd0272fa72e55f78cc75bd91b609',
'metrology.npz':'08d13797b90e916ca6d60fb844986bae754cad47196a3934761e70302c4d196a',
'normal.csv':'b06b5395d33a3727482451c2fd3d0371fb57ea0c49a1d46c5ab93dd9d2cee421',
'trace.npz':'c5f8f2fac8d72df3c2341ff1da73869a854833f4db265100f5b05e20bfb0d43d'}
def recover():
    assert os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0'
    ticket=POOL/'jobs/P04-dev-B09.json'
    t=read(ticket)
    assert t['state']=='ended' and t['exit_code']!=0
    base=Path(t['runtime'])/'work/p04'
    assert base.parents[1].name=='MCP-RL-p04-f05f52002175'
    log=(base/'P04-dev-B09.log').read_text()
    assert 'ValueError: too many values to unpack' in log and log.count("['ok', 'ok', 'ok', 'ok']")==4
    out=ROOT/'work/p04/P04-dev-B09rank'
    out.mkdir(exist_ok=False)
    for name,dig in PIN.items():
        file=base/'P04-dev-B09'/name
        assert sha(file)==dig
        os.link(file,out/name)
    put(out/'recovery.json',dict(original=t,log=log,original_sha=sha(ticket),new_integrations=0,
        correction='select last axis, then the common admissible depths. Advanced indexing before scalar selection had transposed the first two axes.'))
    with (out/'normal.csv').open() as fh:
        rows=list(csv.DictReader(fh))
    for r in rows:
        for k in r:
            if k=='law' or k=='history':continue
            r[k]=int(r[k]) if k in ('parent','trace_id','valid','admissible','nonpeak_ok') else float(r[k])
    with np.load(out/'metrology.npz') as z:
        levels=z['levels'];books=z['energy'];bins=z['force_800us']
    with np.load(out/'trace.npz') as z:
        f=z['force_N'];lengths=z['lengths'];free=z['free_m']
    assert len(rows)==480 and levels.shape==(480,3,7) and np.isfinite(levels).all()
    assert np.max(abs(books[...,7]))<1.e-9 and np.min(books[...,1])>=-1.e-7
    np.testing.assert_allclose(bins.sum(-1)*.0008,levels[...,0],atol=1.e-10)
    for n,r in enumerate(rows):
        assert r['valid']==1 and r['trace_id']==n//5 and r['depth_mm']==DEPTHS[n%5]
        assert r['admissible']==int(r['nonpeak_ok'] and levels[n,:,1].max()<=110.)
        assert levels[n,-1,4]==r['rmse60_N'] and levels[n,-1,5]==r['rmse100_N']
    checks=[];inputs=[]
    for i in range(4):
        v,s=source(i);a,b=pulses(v)[-1]
        inputs.append(dict(s,pulse=[a,b]))
        for k,name in enumerate(MEDIA):
            j=24*i+6*k
            assert np.all(lengths[j:j+6]==b-a)
            p,q=f[j,:b-a],f[j+1,:b-a]
            assert np.array_equal(p,v[a:b,36])
            laws=LAWS[name]
            dt=np.arange(len(p))*DT
            moments=[float(abs((p-q)@np.exp(dt/tau))*DT) for tau in (laws[5],laws[6])]
            height=abs(free[j:j+6:2]-free[j+1:j+6:2]).max()
            assert height<=1.e-9 and max(moments)<1.e-8 and abs((p-q).sum()*DT)<=1.e-8
            checks.append(dict(parent=i,law=name,rms_N=float(np.mean((p-q)**2)**.5),free_m=height,
                               impulse_Ns=float(abs((p-q).sum()*DT)),moments_Ns=moments))
    summarize(out,rows,levels,inputs,checks)
    x=read(out/'summary.json');print({k:x[k] for k in ('planned','valid','admissible','goals','comparable','changed','robust')})
if __name__=='__main__':recover()
