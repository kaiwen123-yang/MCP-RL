from . import b5 as m,b5_learn as fit,b5_control as c,b4_table as data
from .test_b4 import fixture
from .test_z5 import panel as sample_actor
from pathlib import Path
from unittest.mock import patch
import numpy as np,json,tempfile,unittest


def training(n,seed):
    t=fixture(n,3)
    t['V'][...,6]=(t['V'][...,6]>.58)
    t['V'][...,5]-=.2
    t['L'][0,0,0]=False;t['U'][0,0,0]=.3
    mask=data.inclusion(t['U'],seed,2)
    folds=np.random.default_rng(seed+111).permutation(n)%data.CFG['folds']
    rng=np.random.default_rng(seed)
    pred={name:rng.uniform(0.,1.,mask.shape).astype('f4')for name in data.CFG['layers']}
    return t,mask,pred,folds


def pack():
    p=sample_actor()
    for k in fit.CFG['training']:
        for part in ['pre_','post_']:p[part+k]=p[part+'multi'].copy()
    return p


class ExecutedDistribution(unittest.TestCase):
    def test_design(self):
        r,h=m.load()
        m.await_inputs(m.binding())
        self.assertEqual(len(r),41)
        self.assertEqual(sum(q['positions']for q in r.values()),5536)
        self.assertEqual(len({tuple(c.scene(i)[0][k]for k in ['speed','layout','route'])for i in m.IDS}),32)
        status={k:dict(stage='new')for k in r};status[m.GATE]['stage']='done'
        with patch.object(m.s,'get',return_value=dict(enabled=False)):
            m.before_admission(r,status)
            self.assertTrue(m.admit(r[m.END],[],status,r))
            self.assertEqual(m.summary()['fits'],0)
        self.assertEqual(sum(v['stage']=='not_selected'for v in status.values()),39)
        self.assertEqual(sum(v['stage']=='new'for v in status.values()),1)

    def test_mass_and_update(self):
        import torch
        torch.set_num_threads(1)
        logits=torch.tensor([[2.,0.,-1.,0.,2.,0.],[3.,1.,-3.,1.,2.,0.]],requires_grad=True,dtype=torch.float64)
        mask=torch.tensor([[True,False,True,True,False,False],[True,False,False,False,False,False]])
        risk=torch.tensor([[.6,.1,.7,.4,.4,.2],[.5,.5,.5,.5,.5,.5]],dtype=torch.float64)
        z=torch.tensor([[.4,.3,.5,.2,.7,.6],[.8,.1,.1,.9,.5,.1]],dtype=torch.float64)
        q=fit.log_reference(mask,risk,'conditional')
        value,dist=fit.backup(logits,q,z,'conditional')
        grad=torch.autograd.grad(value.sum(),logits)[0]
        self.assertEqual(float(dist.detach().exp()[~mask].sum()),0.)
        self.assertEqual(float(grad[~mask].abs().sum()),0.)
        self.assertEqual(float(grad[1].abs().sum()),0.)
        self.assertAlmostEqual(float(value[1].detach()),.8)
        self.assertTrue(torch.allclose(q.exp().sum(1),torch.ones(2,dtype=torch.float64)))
        calc=logits-m.CFG['penalty']*risk/m.CFG['temperature']
        torch.testing.assert_close(dist.argmax(1),torch.where(mask,calc,-torch.inf).argmax(1))
        h=.000001
        for i in range(6):
            v=torch.zeros_like(logits);v[0,i]=h
            a,b=[fit.backup(logits.detach()+sign*v,q,z,'conditional')[0][0]for sign in (1.,-1.)]
            self.assertAlmostEqual(float((a-b)/(2*h)),float(grad[0,i]),places=7)

    def test_menu_size(self):
        import torch
        x=torch.zeros((6,6),dtype=torch.float64)
        mask=torch.arange(6)[None,:]<=torch.arange(6)[:,None]
        z=torch.ones_like(x)*.47
        for kind in ['screen','conditional','volume']:
            q=fit.log_reference(mask,x+.2,kind)
            v,p=fit.backup(x,q,z,kind)
            observed=v.detach().numpy()
            expected=.47+(m.CFG['temperature']*np.log(np.arange(1,7))if kind=='volume'else 0.)
            np.testing.assert_allclose(observed,expected,atol=1.e-12)
        q=fit.log_reference(mask,torch.arange(6,dtype=x.dtype)[None,:].expand(6,6),'conditional')
        v,p=fit.backup(x,q,z,'conditional')
        np.testing.assert_allclose(v.detach().numpy(),.47,atol=1.e-12)

    def test_hidden_labels_and_closed_actions(self):
        seed=173
        t,mask,pred,folds=training(16,seed)
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as tmp:
            out=Path(tmp)
            def train():
                q=fit.train(out,t,mask,pred,folds,seed,device='cpu',steps=5)
                self.assertEqual(q['n_visible'],16*4*3*2)
                json.dumps(q,allow_nan=False)
                with np.load(out/'actor.npz')as f:return {k:f[k]for k in f.files}
            a=train()
            t['U'][~mask]=np.nan;t['Y'][:]=np.nan;t['R'][:]=np.nan
            b=train()
            for name,v in a.items():np.testing.assert_array_equal(v,b[name])
            for tag,z in fit.targets(t,mask,pred,folds).items():
                np.testing.assert_allclose(z[0,0,0],.3)
            s,r=fit.conditional(t['V'],t['L'])
            np.testing.assert_array_equal(s[0,0,0],[1,0,0,0,0,0])
            self.assertEqual(np.max(abs(r[0,0,0])),0.)
            t['U'][0,0,0,np.flatnonzero(mask[0,0,0])[0]]=.9
            with self.assertRaises(ValueError):fit.targets(t,mask,pred,folds)

    def test_validation_action(self):
        t,mask,pred,folds=training(6,27)
        q=c.lookup(t,pack())
        self.assertTrue(all(r['post'][0]==0 for r in q if r['parent']==3 and r['pre'][0]==0))
        self.assertTrue(all(r['post_regret']>=-1.e-12 for r in q))
        self.assertTrue(all(max(r['pre'])<=2 and min(r['pre'])>=0 for r in q))
        json.dumps(q,allow_nan=False)

    def test_weights_and_freezing(self):
        import hashlib
        payload=sample_actor()
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as tmp:
            p=Path(tmp);up=p/m.u5.PACK;up.mkdir()
            np.savez_compressed(up/'policy.npz',**payload)
            old=dict(digest=m.sha(up/'policy.npz'),models=[],excluded_states=['retained'],training_parents=list(range(16)))
            rows={}
            for seed in m.SEEDS:
                d=p/m.model(seed);d.mkdir()
                extra={stage+'_'+name:payload[stage+'_multi'][0]for name in m.CFG['training']for stage in ['pre','post']}
                np.savez_compressed(d/'actor.npz',**extra)
                original=hashlib.sha256(str(seed).encode()).hexdigest();old['models'].append(original)
                rows[m.model(seed)]=dict(seed=seed,learned=m.sha(d/'actor.npz'),training_parents=list(range(16)),
                                         donor_files={'actor.npz':original})
            d=p/m.PACK;d.mkdir()
            ref=dict(enabled=True,upstream=m.CFG['U5'])
            with patch.object(m,'W',p),patch.object(m.c6,'UP',p),patch.object(m.c6,'pack',return_value=ref),patch.object(
                    m.c6,'signed',return_value=old),patch.object(m.s,'get',side_effect=lambda x:rows[x]):
                rows[m.PACK]=m.pack(d)
                self.assertEqual(m.parameters()['post_joint'].shape,(5,m.u5.motion.core.STRIDE))
                test=fixture(4,101)
                with patch.object(m,'dataset',return_value=test):
                    q=m.validation();self.assertEqual(len(q['rows'])*5,len(q['by_seed']))
                    self.assertEqual(q['parents'],[101,102,103,104])
                (up/'policy.npz').write_bytes(b'corrupted-test-record')
                with self.assertRaises(ValueError):m.parameters()

    def test_compiled_execution(self):
        p=pack()
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as d:
            folder=Path(d);i=16320
            q=c.matrix(folder,i,0,m.w2.sim.inputs(i),p,True)
            self.assertEqual(q['physical'],43)
            self.assertEqual(len(q['comparisons']),48)
            self.assertTrue(all(x['winner_parity']for x in q['rows']))
            self.assertEqual(m.sha(folder/'trace.npz'),q['source'])
            json.dumps(q,allow_nan=False)
