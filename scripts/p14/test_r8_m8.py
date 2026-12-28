"""Read-only study checks. No lease is requested by these tests."""
import unittest,numpy as np
from . import r8,v8,m8,m8_driver as drive
from .common import read,sha
from .z5_policy import neural

class Study(unittest.TestCase):
    def test_graph(self):
        for mod,total,accepted in [(r8,368,120),(v8,64,574),(m8,195,0)]:
            rows,_=mod.load()
            self.assertEqual((len(rows),len(mod.ledger.done)),(total,accepted))
            self.assertFalse(set(mod.ledger.done)&{r['logical'] for r in rows.values()})
            self.assertEqual(len({r['logical']for r in rows.values()}),len(rows))
            before=set()
            for k,r in rows.items():
                self.assertTrue(set(r['needs'])<=before);before.add(k)
            doc=read(mod.REG)
            self.assertEqual((doc['deadline'],doc['wall_deadline_enabled'],doc['kill_on_conversation_end']),(None,False,False))
    def test_only_missing(self):
        j=r8.j
        r,h=r8.load()
        gate=r[r8.ledger.key(j.GATE)]
        left=[r[k]['logical']for k in gate['needs']]
        self.assertEqual(len(left),44)
        self.assertEqual(len(set(left)|{j.job('tree',i)for i in j.plant.TRAIN if j.job('tree',i) in r8.ledger.done}),96)
        self.assertEqual(min(r.values(),key=r8.priority)['logical'],j.job('tree',16547))
    def test_legacy_edges(self):
        rows,_=v8.load()
        for i in [15110,15118]:
            self.assertIn(v8.ledger.key(v8.u5.panel(i)),rows[v8.ledger.key(v8.c6.job(i))]['needs'])
    def test_inference(self):
        rng=np.random.default_rng(191228);models={}
        for key,d,k in [('pre_',100,3),('post_',199,6)]:
            for name in ['short','late','direct','ips']:
                w=rng.normal(size=(6,2*d+48*(d+1)+49*k))
                w[:,d:2*d]=1;models[key+name]=w
        new=drive.combine(models)
        for key,d,k in [('pre_',100,3),('post_',199,6)]:
            x=rng.normal(size=d);f=lambda z:neural(new[key+z],x,k)
            np.testing.assert_allclose(f('mix'),.75*f('short')+.25*f('late'),atol=1e-10)
            np.testing.assert_allclose(f('direct'),f('matchdirect'),atol=1e-10)
    def test_design(self):
        self.assertEqual(len(set(m8.IDS)),96)
        for learned in [True,False]:
            for long in [True,False]:
                arms=drive.design(learned,long)
                for a,b,kind in drive.comparisons(learned,long):
                    if kind=='visible':
                        self.assertEqual(arms[a][1],arms[b][1])
                        self.assertEqual(arms[a][0][4],0)
                        self.assertEqual(arms[b][0][4],0)
                    if kind=='return':
                        self.assertEqual(arms[a][0],arms[b][0])
                        self.assertEqual(arms[a][1][-1]%32,arms[b][1][-1]%32)
    def test_blind(self):
        v=np.zeros(199);self.assertFalse(drive.allow(v))
        v[100:]=1e6;self.assertFalse(drive.allow(v))
        v[4],v[39]=20,.16;self.assertTrue(drive.allow(v))
