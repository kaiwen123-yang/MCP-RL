"""CPU tests for P08. No simulation, queue, result files or policy updates."""
import numpy as np
from p08.rigid_control import design,configure,correct

def test_schedule():
    from p04.e12_eval import schedule
    seen=set()
    matrices={p:schedule(p) for p in ('now','straight','lag30')}
    for i in range(90):
        plan=design(i)
        seen.add((plan['panel'],plan['seed'],plan['family'],plan['offset_ms']))
        m=configure(plan,matrices[plan['panel']])
        assert len(set(m['world']))==64
        for k,v in m.items():
            x=v.reshape(-1,6,64)
            assert (x==x[:,:1]).all(),k
        a=m['restart'] if plan['family']=='A' else m['stop']
        assert np.all((m['fork']-a)*20==plan['offset_ms'])
    assert len(seen)==90

def test_probe():
    import torch
    from types import SimpleNamespace
    torch.manual_seed(110)
    torch.set_num_threads(1)
    sim=SimpleNamespace(q=torch.randn(384,19),v=torch.randn(384,18),
        neutral=torch.zeros(12),scale=torch.tensor([.18,.32,.4]*4))
    actor=torch.nn.Linear(45,12)
    x=torch.randn(384,45)
    raw=actor(x).tanh()
    arm=torch.arange(6).repeat_interleave(64)
    for family in ('A','B'):
        for t in (0,6,10):
            age=torch.full((384,),t)
            fz=torch.rand(384,4).round()*60
            for enabled in (False,True):
                out=correct(family,actor,x,raw,sim,x[:,[1,4]]*.7,fz,age,torch.full((384,),enabled),arm)
                delta=((out-raw)*sim.scale).abs().amax(1).reshape(6,-1).amax(1)
                assert delta[0]==delta[5]==0 and delta.max()<=.030001
                if not enabled or (family=='B' and t>=10):
                    assert torch.equal(raw,out)
                elif family=='B':
                    assert bool(delta[2]>0)==(t<5)
                    assert bool(delta[1]>0)==(5<=t<10)
                    assert bool(delta[3]>0)==(5<=t<10)
                else:
                    assert bool((delta[1:5]>0).all())

if __name__=='__main__':
    test_schedule()
    test_probe()
    print('90 block identities, fork times, matching, permissions and action bounds verified')
