from . import z5 as m, z5_policy as p, j4_core as c
from .test_b4 import fixture
from pathlib import Path
import numpy as np, unittest, tempfile, json


def panel():
    t=fixture(12,5)
    rng=np.random.default_rng(21)
    weights=[]
    for j in range(5):
        w={'selection':p.table.inclusion(t['U'],212+j,2)}
        for name in m.b4.CFG['methods']:
            for part,dim,n in [('pre',100,p.PWIDTH),('post',199,c.STRIDE)]:
                a=rng.normal(size=n)*.015
                a[:dim]=0.;a[dim:dim*2]=1.
                if part=='pre':a[-1]+=1.
                w[part+'_'+name]=a
        weights.append(w)
    return p.make_table(t,weights)


class Delivery(unittest.TestCase):
    def test_setup(self):
        pack=panel()
        rows,reg=m.load()
        self.assertEqual(len(rows),322)
        m.await_inputs(m.binding())
        self.assertEqual(len(p.variants(True)),34)
        self.assertEqual(len(p.variants(False)),11)
        for key,item in p.variants(True).items():
            w=p.parameters(pack,item)
            self.assertTrue(w.flags.c_contiguous and np.isfinite(w).all())
            self.assertFalse(w[2] and w[3])

    def test_online(self):
        pack=panel()
        start=c.w2.sim.inputs(16320)
        cases=['origin','fixed','rule_0_1','rule_2_0','rule_screen','rule_return','knn','ips','direct',
               'multi','masked','masked_p1','multi_screen','multi_return','multi_p2_screen','multi_p2_return']
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as td:
            r=m.matrix(Path(td),16320,1,start,pack,True,subset=cases)
            json.dumps(r,allow_nan=False)
            self.assertEqual(r['physical'],len(cases))
            self.assertLessEqual(r['unique_saved'],r['physical'])
            self.assertTrue(all(x['winner_parity']for x in r['rows']))
            self.assertEqual(len({x['before_packet']for x in r['rows']}),1)

    def test_latency_fallback(self):
        pack=panel()
        start=c.w2.sim.inputs(16320)
        d,w,r=c.scene(16320)
        q=p.parameters(pack,p.variants(True)['multi_return'])
        q[7]=1.e-12
        a,*rest=c.rollout(c.w2.sim.environment(p.LIB),start,d,w[0],r,q,library=p.LIB)
        tr=rest[-2]
        p.verify_actor(a,tr,pack,p.variants(True)['multi_return'])
        self.assertTrue(a['probe_miss']and a['post_miss'])
        self.assertEqual(a['selected'],0)
        self.assertEqual(a['pre'],0)
        ref,*_=c.rollout(c.w2.sim.environment(c.LIB),start,d,w[0],r,c.config(0,0))
        self.assertEqual(ref['ctrl_hash'],a['ctrl_hash'])
