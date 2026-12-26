from . import x2,x3,s,y,o_sim
from .common import *
import numpy as np,unittest
class Component(unittest.TestCase):
    def test_graph(self):
        x3.await_inputs(x3.binding())
        rows,_=x3.load()
        self.assertEqual(len(rows),9)
        self.assertEqual(sum(r['positions']for r in rows.values()),320)
        self.assertEqual(sum(1 for j in x2.TEST if x3.prior(x2.job('entry',j))['entered']),24)
    def test_replay(self):
        i=16464
        with np.load(x3.XW/x2.job('entry',i)/'integration.npz') as q:state=q['q0'],q['state']
        env=o_sim.environment(x2.LIB)
        a=next(r for r in x3.prior(x2.job('control-check',i))['arms']if r['scene']=='grip16'and r['variant']=='mid')
        b,*_=x2.scene(env,state,i,'grip16','mid','check')
        self.assertEqual(a['ctrl_hash'],b['ctrl_hash'])
        self.assertEqual(a['slip_m'],b['slip_m'])
        self.assertEqual(len(x2.settings('shear')['obs']),19)
        self.assertEqual(x2.settings('shear')['obs'][13],4)
