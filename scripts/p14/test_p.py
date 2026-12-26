from . import p, o_sim
from .common import read,sha
import numpy as np
import unittest
class Table(unittest.TestCase):
    def test_design(self):
        rows,_=p.load()
        self.assertEqual(len(rows),41)
        self.assertEqual(sum(x['positions']for x in rows.values()),2960)
        self.assertEqual(len(rows[p.END]['needs']),40)
        p.await_inputs(p.binding())
        self.assertEqual(len(set(p.design(i)['conditions'][3]for i in p.PARENTS)),40)
        for g in range(5):
            subs=[p.design(i)for i in p.PARENTS if p.design(i)['fold']==g]
            self.assertEqual(len(set((r['route'],r['length'],r['parent']%2)for r in subs)),8)
    def test_mask(self):
        rng=np.random.default_rng(64)
        z=rng.normal(size=(115,128));e=rng.normal(size=z.shape)
        x=p.observe(z,e,100,104,1)
        self.assertEqual(x.shape,(8,52))
        z[103:]=0.;e[104:]=0.;z[:,:37]=10
        e[:,12:64]=0.
        y=p.observe(z,e,100,104,1)
        np.testing.assert_array_equal(x,y)
    def test_upper_bound(self):
        a=np.ones((5,4,3,6))
        self.assertEqual(p.oracle(a)[2].max(),0)
        for i in range(4):a[:,i,:,i]=2
        self.assertAlmostEqual(p.oracle(a)[2].mean(),.75)
        self.assertFalse(p.summary([dict(spec={'parent':1},rows=[],physical=0)])['permission'])
    def test_same_prefix(self):
        source=o_sim.inputs(16320)
        obs=o_sim.observer('history_2601')
        env=o_sim.environment()
        kw=dict(env=env,start=source,parent=16320,n=1900,obs=obs,route=0,terrain='slick',
                map_params=p.design(p.BEGIN)['conditions'][1],length=.135)
        a,z,e,ref=o_sim.run(**kw)
        td=a['decision']
        self.assertGreater(td,0)
        b,v,w,_=o_sim.run(**kw,post=2)
        self.assertTrue(p.same(z,v,td))
        self.assertTrue(np.array_equal(p.observe(z,e,a['event'],td,a['watch']),p.observe(v,w,b['event'],td,b['watch'])))
        self.assertEqual(len(p.milestones(a,z,e,ref)),24)
        self.assertEqual(len(p.loss(a)),2)

    def test_end_to_end_ticket(self):
        from . import p2,n
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        p2.await_inputs(p2.binding())
        rows,_=p2.load()
        self.assertEqual(len(rows),41)
        self.assertFalse(set(rows)&set(p.build()))
        self.assertEqual(sum(x['positions']for x in rows.values()),2960)
        # Exercise the unmodified outer loop, including locator, all branches,
        # pre/post equality, serialization, metadata and early error handling.
        def fake(*args,**kwargs):
            u=np.zeros((60,128));e=u.copy()
            u[:,2]=.3;u[:,19]=.9;u[24:28,74]=1.
            u[24:,37]=kwargs.get("post",0)*.02
            u[20:,38]=kwargs.get("pre",0)*.01
            return dict(event=20,watch=0,decision=24,patch_tick=19,consumed=24,
              loaded_success=True,rmse=.04,slip_m=.04,target_m=4.,attainment=1.,
              max_yield_m=.0,ctrl_hash=p.hash_rows(u[:,37:49])),u,e,np.zeros((60,3))
        with TemporaryDirectory(dir=p.W) as d:
            with patch.object(o_sim,"run",side_effect=fake) as mock,patch.object(o_sim,"save"):
                rec=p2.run(Path(d),rows[p2.job(p.BEGIN)],'technical')
                self.assertEqual(mock.call_count,74)
                self.assertEqual(rec['physical'],74)
                saved=read(Path(d)/'data.json')
                self.assertTrue(saved['eligible'])
                self.assertEqual(len(saved['rows']),72)
                self.assertEqual(saved['table'],sha(Path(d)/'table.npz'))
                self.assertTrue(all(x['paired_prefix']for x in saved['rows']))
                self.assertEqual(sum(x['changed_by_slot'] for x in saved['rows']),60)
