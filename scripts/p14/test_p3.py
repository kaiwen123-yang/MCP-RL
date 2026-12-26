from . import p,p3,o_sim
import unittest,numpy as np
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

class Latch(unittest.TestCase):
    def test_dependency(self):
        p3.await_inputs(p3.binding())
        rows,_=p3.load()
        self.assertEqual(len(rows),41)
        self.assertEqual(sum(r['positions']for r in rows.values()),2960)
        self.assertFalse(set(rows)&set(p3.p2.build()))
    def test_clock(self):
        i=16384
        root,rec=p3.original(i)
        self.assertEqual([v['event']for v in rec['rows'][::18]],[1788,1788,1789,1798])
        env=o_sim.environment(p3.LIB)
        old=[]
        for j in (0,3):
            a,z,e,_=o_sim.run(env,o_sim.inputs(i),i,.9,route=0,terrain=p.FAMILIES[j],length=.135,
              map_params=rec['spec']['conditions'][j],offset=rec['locator_x']-(.68+1.9*.9),obs=o_sim.observer('history_2601'),n=1810)
            self.assertEqual(a['event'],1788)
            old.append(p.observe(z,e,a['event'],a['decision'],a['watch'])[:4])
            with np.load(root/(rec['rows'][18*j]['key']+'.npz')) as x:np.testing.assert_array_equal(z[:,37:49],x['command'][:1810])
        np.testing.assert_array_equal(*old)
    def test_reuse_and_recompute(self):
        import json
        i=16384
        def sim(*args,**kw):
            obs=np.zeros((60,128));z=obs.copy()
            z[:,2]=.3;z[:,19]=.9;z[24:28,74]=1.
            z[24:,37]=kw.get('post',0)*.02;z[20:,38]=kw.get('pre',0)*.01
            r=dict(event=20,watch=0,decision=24,patch_tick=19,consumed=24,loaded_success=True,
               rmse=.04,slip_m=.04,target_m=4.,attainment=1.,max_yield_m=.0,input_sha='in',ctrl_hash=p.hash_rows(z[:,37:49]))
            return r,z,obs,np.zeros((60,3))
        with TemporaryDirectory(dir=p.W)as folder,patch.object(o_sim,'save'),patch.object(o_sim,'run',side_effect=sim):
            d=Path(folder);v=p.physical(d,i)
            old=json.loads(json.dumps(v))
            for t in old['rows']:
                t['trajectory_sha256']='h'
                if t['field']==3:t['event']=23
            with patch.object(p3,'original',return_value=(d,old)),patch.object(p3,'sha',return_value='h'):
                v2=p3.physical(d,i)
                self.assertTrue(v2['eligible'])
                self.assertEqual(v2['reused'],54)
                self.assertEqual(v2['physical'],23)
                self.assertEqual([x['key']for x in v2['rows']],[x['key']for x in v['rows']])
