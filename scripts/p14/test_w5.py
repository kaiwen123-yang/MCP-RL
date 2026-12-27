import unittest
from pathlib import Path
import tempfile,numpy as np
from . import w5 as g


class Extent(unittest.TestCase):
    def test_dag(self):
        g.await_inputs(g.binding())
        rows,_=g.load()
        self.assertEqual(len(rows),37)
        self.assertEqual(sum(r['positions'] for r in rows.values()),384)
        self.assertEqual(g.STRESS,[14484,14488,14493,14495])
        for i in g.IDS:
            self.assertEqual(len(g.upstream(i)),1 if i in g.LONG else 2)

    def test_exact_prefix(self):
        i=16320
        begin=g.w2.sim.inputs(i)
        d=dict(parent=i,speed=.5,route=0,bend=1,layout='tile_0.36',frac=.25)
        ref=g.w2.commands(d,1700)
        a=g.w4.options(d,g.w2.sim.environment(g.w2.LIB),'period','clean',len(ref))
        v,z,e,r,t=g.w2.invoke(a,d,begin,g.w4.SURFACES['both'],ref)
        l=g.w2.measure(v,z,e,r,t)
        g.w4.observe(v,z,e)
        v.update(actual_gait='period',profile='both',clock='clean')
        with tempfile.TemporaryDirectory(dir=g.ROOT/'work')as td:
            f=Path(td)/'initial.npz'
            v['trajectory_sha256']=g.w2.store_trace(f,z,e,r,t,l)
            b,q,*_=g.trace(g.w2.sim.environment(g.d4.WIDE),d,begin,v,ref)
            g.compare(b,q,v,f)
            self.assertTrue(v['covered']and b['same'])
            self.assertIsNone(b['first_outside_tick'])
            self.assertGreater(b['all_new_assignments'],0)
            q[1,38]+=.0001
            with self.assertRaises(ValueError):g.compare(b,q,v,f)
