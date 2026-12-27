import unittest
from . import d4
import json, numpy as np


class Contact(unittest.TestCase):
    def test_integrity(self):
        a=d4.binding()
        d4.await_inputs(a)
        self.assertEqual(len(d4.load()[0]),39)
        self.assertEqual(sum(len(c)for c in d4.groups()),532)
        self.assertEqual(sum(len(q[2])for q in d4.cases()),712)

    def test_representatives(self):
        env=d4.w2.sim.environment(d4.LIB)
        cases=d4.cases()
        for index in (0,110,230,310,334,348,398,422,472,516):
            r=d4.replay(env,cases[index])
            self.assertNotIn(r['geometry'],(26,39,52,65))
            self.assertEqual(r['cause']=='joint_range',r['stop']=='joint_range')
            print(index,r['stop'],r['body'],r['cause'],r['depth'],r['time'],flush=True)
            json.dumps(r,allow_nan=False)

    def test_preclamp(self):
        w=d4.w2
        start=w.sim.inputs(16320)
        d=dict(parent=16320,speed=.5,route=0,layout='tile_0.36',frac=.24,bend=1)
        n=1750;ref=w.commands(d,n)
        for material in (w.MATERIAL['thin_coupled'],w.MATERIAL['t1down']):
            trials=[]
            for lib in (w.LIB,d4.LIB,d4.WIDE):
                env=w.sim.environment(lib)
                a,z,e,r,t=w.invoke(w.params('period',d['speed'],env,n),d,start,material,ref)
                trials.append(z[:,:49])
                if lib!=w.LIB:self.assertEqual(d4.read_diagnostic(lib)[4],0)
            self.assertTrue(all(np.array_equal(trials[0],v)for v in trials[1:]))
