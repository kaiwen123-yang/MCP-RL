"""CPU-only synthetic tests, no optimizer, fixture files or plant integration."""
import io
import unittest
import torch
from medium_model import MediumForce, HISTORY


class MediumTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(120412)
        self.x = torch.randn(2, HISTORY, 39)
        self.pd = torch.tensor([[20., 70., 0., 1.], [5., 15., 40., 100.]])

    def test_precision_shapes_and_gradients(self):
        self.assertEqual(HISTORY, 65)
        for kind in ('teacher','student'):
            net = MediumForce(kind)
            size = sum(p.numel() for p in net.parameters())
            print(kind, size, flush=True)
            self.assertTrue(14_000_000 <= size <= 22_000_000 if kind=='teacher' else size < 600_000)
            self.assertEqual(net.mean.shape, (39,))
            self.assertEqual(net.scale.shape, (39,))
            net.mean.add_(.1)
            net.scale.mul_(1.2)
            for amp in (False, True):
                net.zero_grad(set_to_none=True)
                with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
                    q, l = net(self.x, self.pd)
                self.assertEqual(q.shape, (2,4,3))
                self.assertEqual(l.shape, (2,4,2))
                self.assertEqual(q.dtype, torch.float32)
                self.assertEqual(l.dtype, torch.float32)
                self.assertTrue(torch.isfinite(q).all() and torch.isfinite(l).all())
                self.assertTrue((q>=0).all() and (q.diff(dim=-1)>=0).all())
                (q.mean() + l.square().mean()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in net.parameters()))
            with self.assertRaises(ValueError):
                net(self.x[:,1:],self.pd)
            with self.assertRaises(ValueError):
                net(self.x,self.pd[:,1:])

    @torch.no_grad()
    def test_multirate_and_order(self):
        enc = MediumForce('teacher').encoder.eval()
        x = torch.arange(65 * 39).reshape(1,65,39).float()
        cache = {}
        def remember(name):
            def grab(mod,args):
                cache[name] = args[0]
            return grab
        hooks = [getattr(enc,k).register_forward_pre_hook(remember(k))
                 for k in ('slow','mid','pair','fast')]
        self.assertEqual(enc.tokens(x).shape, (1,4,10,448))
        for hook in hooks:hook.remove()
        for leg in range(4):
            ids = [o + leg*3 + i for o in (0,12,24) for i in range(3)] + [36,37,38]
            raw = x[0,:,ids]
            pieces = [cache[k][0,leg].reshape(-1,12) for k in ('slow','mid','pair')]
            pieces.append(cache['fast'][0,leg,:,:12])
            torch.testing.assert_close(torch.cat(pieces), raw)
            torch.testing.assert_close(cache['fast'][0,leg,:,12:], raw[62:] - raw[61:64])

    @torch.no_grad()
    def test_causal_prefix_and_pd(self):
        net = MediumForce('teacher').eval()
        saved = []
        hooks = [layer.register_forward_hook(lambda mod, args, result: saved.append(result.clone()))
                 for layer in net.encoder.layers]
        q,l = net(self.x,self.pd)
        orig = saved[:]
        saved.clear()
        alt = self.x.clone()
        alt[:,62:] += 1.4
        qq,_ = net(alt,self.pd)
        for hook in hooks:hook.remove()
        for u,v in zip(orig[:-1],saved[:-1]):
            torch.testing.assert_close(u[:,:,:7],v[:,:,:7],rtol=0,atol=0)
        self.assertFalse(torch.allclose(q,qq))
        self.assertFalse(torch.allclose(q,net(self.x.flip(1),self.pd)[0]))
        q2,l2 = net(self.x,self.pd+50)
        self.assertTrue((q2[:,:,1]>q[:,:,1]).all())
        self.assertTrue(torch.equal(l,l2))
        other = self.x.clone()
        other[1].fill_(7)
        self.assertTrue(torch.equal(net(other,self.pd)[0][0],q[0]))

    @torch.no_grad()
    def test_trace_and_reload(self):
        net=MediumForce('student').eval()
        net.mean.add_(.32)
        net.scale.mul_(.7)
        data=io.BytesIO()
        torch.save(net.state_dict(),data)
        data.seek(0)
        other=MediumForce('student').eval()
        other.load_state_dict(torch.load(data,map_location='cpu',weights_only=True))
        example=(self.x[:1].contiguous(),self.pd[:1].contiguous())
        traced=torch.jit.freeze(torch.jit.trace(other,example))
        for obs,pd in (example,(self.x,self.pd),(self.x.flip(1),self.pd+5)):
            q,l=net(obs,pd)
            tq,tl=traced(obs,pd)
            torch.testing.assert_close(tq,q,atol=1.e-5,rtol=1.e-5)
            torch.testing.assert_close(tl,l,atol=1.e-6,rtol=1.e-5)


if __name__=='__main__':
    unittest.main(verbosity=2)
