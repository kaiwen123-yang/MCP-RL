from . import m
import unittest,numpy as np
class Speed(unittest.TestCase):
    def test_grid(self):
        rows,_=m.load();self.assertEqual(len(rows),29)
        self.assertEqual(sum(v['positions']for v in rows.values()),256)
        self.assertTrue(all(not (v['cost'][2])for v in rows.values()))
        self.assertEqual(set(rows[m.END]['needs']),set(rows)-{m.END})
    def test_signal(self):
        from . import m_speed as sim
        from .i_native import request
        np.testing.assert_array_equal(sim.frozen,m.read(m.PLAN)['preset'])
        self.assertEqual(m.sha(sim.xml),m.read(m.PLAN)['model'])
        for t in range(3):
            for v in sim.speeds:
                a=sim.commands(v,t,-1,6000)
                np.testing.assert_allclose(a,[request(r*.002,v,('straight','turn','brake')[t],-1)for r in range(6000)],rtol=1.e-12,atol=1.e-12)
        z=sim.commands(1.2,3,1,30000)
        self.assertTrue(np.isfinite(z).all()and z[-1,0]>.4)
        self.assertLess(abs(np.diff(z[:,1])).max(),.001)
    def test_threshold(self):
        import copy
        v=dict(stage='fresh',speed=.9,task=0,success=True,rmse=.03,stop=None)
        d=[copy.copy(v) for j in range(24)]
        for x in d[:2]:x.update(success=False,stop='physical_fall/nonfoot')
        self.assertTrue(m.summarize(d)['fresh']['0.9/all']['passed'])
        self.assertFalse(m.summarize(d[:-1])['fresh']['0.9/all']['passed'])
        d[2].update(success=False,stop='invalid_command')
        self.assertFalse(m.summarize(d)['fresh']['0.9/all']['passed'])
    def test_replay_gates(self):
        from . import m_speed as sim
        env=sim.plant()
        self.assertEqual(m.sha(sim.library),m.read(m.PLAN)['binary'])
        self.assertTrue(np.array_equal(sim.entry(15800,2,0),sim.entry(15800,2,2)))
