import unittest, collections, itertools, json, tempfile
from . import w4 as w
import numpy as np
from pathlib import Path


class Timing(unittest.TestCase):
    def test_grid(self):
        rows, _ = w.load()
        self.assertEqual(len(rows), 450)
        self.assertEqual(sum(v['positions'] for v in rows.values()),10880)
        w.await_inputs(w.binding())
        keys = [tuple(w.assignment(i)[k] for k in ['route','layout','speed']) for i in w.BLOCKS['grid']]
        self.assertEqual(len(set(keys)),64)
        for b in ('fast','stress'):
            self.assertEqual(len({(w.assignment(i)['route'],w.assignment(i)['layout']) for i in w.BLOCKS[b]}),16)
        for i in w.SHORT:
            self.assertEqual(len(set(itertools.chain.from_iterable(w.conditions(i,g) for g in range(3)))),108)

    def test_no_tuning_from_stress(self):
        records = [dict(parent=i,cohort=w.assignment(i)['cohort'],speed=w.assignment(i)['speed'],clock=clock,profile=material,
                   variant=tag,qualified=False)
                   for i in w.SHORT for g in range(3) for material,clock,tag,_ in w.conditions(i,g)]
        r=w.select(records)
        for v in records:
            if v['clock']=='band_fifo' or v['cohort']!='grid':v.update(qualified=True)
        self.assertEqual(r,w.select(records))
        self.assertTrue(all(t[2]==288 for z in r['totals'].values() for t in z.values()))
        for i in w.BLOCKS['long']:
            self.assertEqual(len(list(w.conditions(i,3,r['selected']))),12)

    def test_interoperability(self):
        env=w.w2.sim.environment(w.w2.LIB)
        start=w.w2.sim.inputs(16320)
        d=w.assignment(14400)
        n=600
        ref=w.w2.commands(d,n)
        for mode,tag in [('both','short'),('period','period')]:
            a=w.w2.params(mode,d['speed'],env,n)
            b=w.options(d,env,tag,'clean',n)
            out=[]
            for p in (a,b):
                m,z,e,r,t=w.w2.invoke(p,d,start,w.SURFACES['smooth'],ref)
                w.w2.measure(m,z,e,r,t)
                w.observe(m,z,e)
                json.dumps(m,allow_nan=False)
                out.append(z[:,:49])
            self.assertTrue(np.array_equal(*out))

    def test_dependent_paths(self):
        start=w.w2.sim.inputs(16320)
        # Small non-evaluation fixture, all conditions and exact selected-arm reuse.
        before=w.CFG.copy()
        try:
            w.CFG.update(ticks=200,long_ticks=200)
            with tempfile.TemporaryDirectory(dir=w.ROOT/'work') as td:
                path=Path(td)
                for g in range(3):
                    v=w.run_matrix(path,14400,g,start)
                    self.assertEqual(v['physical'],36)
                    json.dumps(v,allow_nan=False)
                v=w.run_matrix(path,14496,3,start,{'0.3':'period'})
                self.assertEqual(v['physical'],8)
                self.assertEqual(len(v['rows']),12)
                json.dumps(v,allow_nan=False)
        finally:
            w.CFG.update(before)
