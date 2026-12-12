"""CPU synthetic tests. Run python -B test_model.py. No optimizer or robot steps."""
import io
import unittest
import torch
from force_transformer import ForceTransformer, HISTORY


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(20261212)

    def test_shapes_gradient_and_precision(self):
        sizes = {}
        for name, t in HISTORY.items():
            net = ForceTransformer(name)
            sizes[name] = sum(p.numel() for p in net.parameters())
            self.assertEqual(tuple(net.mean.shape), (39,))
            self.assertEqual(tuple(net.scale.shape), (39,))
            net.scale[0] = .37
            x = torch.randn(3, t, 39)
            pd = torch.rand(3, 4) * 80
            for amp in (False, True):
                net.zero_grad(set_to_none=True)
                with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
                    q, logits = net(x, pd)
                self.assertEqual(q.shape, (3, 4, 3))
                self.assertEqual(logits.shape, (3, 4, 2))
                self.assertEqual(q.dtype, torch.float32)
                self.assertEqual(logits.dtype, torch.float32)
                self.assertTrue(torch.isfinite(q).all() and torch.isfinite(logits).all())
                self.assertTrue((q >= 0).all() and (q.diff(dim=-1) >= 0).all())
                (q.mean() + logits.square().mean()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in net.parameters()))
            with self.assertRaises(ValueError):
                net(x[:, :-1], pd)
        self.assertEqual(list(sizes), ['temporal9','temporal33','leg33','leg33res'])
        self.assertTrue(min(sizes.values()) > 1_000_000 and max(sizes.values()) < 2_000_000)
        self.assertLess(max(sizes.values()) / min(sizes.values()), 1.01)
        print('parameters', sizes, flush=True)

    @torch.no_grad()
    def test_prefix_and_time_order(self):
        for name,t in HISTORY.items():
            net = ForceTransformer(name).eval()
            x = torch.randn(2, t, 39)
            changed = x.clone()
            changed[:, -1] += torch.randn_like(changed[:, -1]) * 2
            y = torch.ones(2, 4)
            traces = []
            def track(block, args, result):
                if block.causal:
                    traces.append(result[:, :-1].clone())
            hooks = [block.register_forward_hook(track) for block in net.blocks]
            base = net(x, y)[0]
            old = traces[:]
            traces.clear()
            altered = net(changed, y)[0]
            for h in hooks:
                h.remove()
            self.assertEqual(len(old), 3 if net.legwise else 4)
            for u, v in zip(old, traces):
                torch.testing.assert_close(u, v, atol=0., rtol=0.)
            self.assertFalse(torch.allclose(base, altered))
            self.assertFalse(torch.allclose(base, net(x.flip(1), y)[0]))
            mixed = x.clone()
            mixed[1].fill_(7.)
            torch.testing.assert_close(base[0], net(mixed, y)[0][0], atol=0., rtol=0.)

    @torch.no_grad()
    def test_leg_patch_layout(self):
        net = ForceTransformer('leg33')
        x = torch.arange(33 * 39).reshape(1, 33, 39).float()
        cache = []
        hook = net.embed.register_forward_pre_hook(lambda module, args: cache.append(args[0]))
        net._encode(x)
        hook.remove()
        for leg in range(4):
            ids = [offset + 3 * leg + j for offset in (0, 12, 24) for j in range(3)] + [36,37,38]
            torch.testing.assert_close(cache[0][0, leg].reshape(33, 12), x[0, :, ids])

    @torch.no_grad()
    def test_pd_and_weight_roundtrip(self):
        for name, t in HISTORY.items():
            net = ForceTransformer(name).eval()
            net.mean.add_(.4)
            net.scale.mul_(2.)
            x = torch.randn(2,t,39)
            pd = torch.zeros(2,4)
            q1,l1 = net(x,pd)
            q2,l2 = net(x,pd+80.)
            self.assertEqual(not torch.equal(q1,q2), name=='leg33res')
            self.assertTrue(torch.equal(l1,l2))
            data = io.BytesIO()
            torch.save(net.state_dict(), data)
            data.seek(0)
            other = ForceTransformer(name).eval()
            other.load_state_dict(torch.load(data, map_location='cpu', weights_only=True))
            q3,l3 = other(x,pd)
            self.assertTrue(torch.equal(q1,q3) and torch.equal(l1,l3))


if __name__ == '__main__':
    unittest.main(verbosity=2)
