"""CPU-only, no files written. Check the production update on real train rows."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import io
import gc
from p07 import comparison as c
from p07 import force as f
import torch
import numpy as np


def check_updates():
    assert f.code()==c.REFERENCE
    torch.set_num_threads(1)
    d,a,ids,pairs,stats=f.data('cpu')
    seed=7661
    grid,n=f.sample_grid(ids[0],pairs[0],seed)
    # Four genuine matched pairs. Neither held-out split is scored.
    idx=torch.as_tensor(grid[0,:8])
    z={k:v[idx] for k,v in d.items()}
    for arm in ('joint','independent','tiny','full'):
        torch.manual_seed(50800+seed)
        if arm=='joint':
            net=f.Forecast('joint',a['action'].shape[1])
            f.source(net,seed)
        else:
            net=c.Comparison(arm,a['action'].shape[1],seed)
        acts=a['action'][ids[0]]
        net.centre.copy_(torch.from_numpy(acts.mean(0)))
        net.scale.copy_(torch.from_numpy(acts.std(0).clip(.15)))
        if arm=='joint':
            original=f.digest(net)
        elif arm!='tiny':
            assert f.digest(net)==original
        trunk,head=c.parameter_groups(net)
        count=sum(t.numel() for t in trunk+head)
        if arm=='independent':
            assert count==24833419
        opt=torch.optim.AdamW([{'params':trunk},{'params':head}],betas=(.9,.98),
                              weight_decay=.01,eps=1e-8,fused=True)
        loss=c.independent_objective if arm=='independent' else f.objective
        terms,h=c.update(net,z,4,loss,opt,trunk+head,1,2.e-4 if arm=='tiny' else 7.e-6,'cpu')
        assert torch.isfinite(terms).all()
        assert h['optimizer_steps']==1 and len(opt.state)==len(trunk+head)
        assert all(torch.isfinite(t.grad).all() for t in trunk+head)
        del opt,trunk,head
        net.eval()
        with torch.inference_mode():
            args=tuple(z[k]for k in f.INPUTS)
            y=net(*args)
            pred=f.forecast(y,z['horizon'])
            assert all(torch.isfinite(v).all() for v in pred.values())
            if arm=='independent':
                assert y['logw'].shape[1]==16
                assert torch.allclose(pred['p_risk_redraw'],pred['p_risk'],atol=2e-5)
                # Four components re-drawn independently in each channel
                # must match the analytical redraw of the unexpanded base.
                raw=f.Forecast.query(net,net.encode(args[0]),*args[1:])
                ref=f.forecast(raw,z['horizon'])
                assert torch.allclose(pred['p_risk'],ref['p_risk_redraw'],atol=2e-5)
                assert torch.allclose(pred['p_confirm'],ref['p_confirm'],atol=2e-5)
        with torch.no_grad():
            expected=f.digest(net)
            data=io.BytesIO()
            torch.save(dict(model=net.state_dict(),step=1,arm=arm),data)
            del net
            data.seek(0)
            ck=torch.load(data,weights_only=True,map_location='cpu')
            data.close()
            test=(f.Forecast if arm=='joint' else c.Comparison)(arm,a['action'].shape[1])
            test.load_state_dict(ck['model'],strict=True)
            del ck
            assert f.digest(test)==expected
            test.eval()
        with torch.inference_mode():
            out=test(*args)
            assert all(torch.equal(y[k],out[k]) for k in y)
            del test,out
        print(arm,count,h,'exact CPU reload',flush=True)
        gc.collect()


if __name__=='__main__':
    check_updates()
