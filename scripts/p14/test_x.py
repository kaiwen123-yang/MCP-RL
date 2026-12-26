import unittest,numpy as np,json
from .common import *
from . import x,s2,y,o_sim as sim

class Transfer(unittest.TestCase):
    def test_design(self):
        x.await_inputs(x.binding())
        rows,_=x.load()
        self.assertEqual((len(rows),sum(r['positions']for r in rows.values())),(57,992))
        self.assertEqual(len(list(x.rows('transfer',16448))),48)
        for z in range(8):
            v=x.params('b'+str(z),z)['obs']
            self.assertEqual(int(v[9]>0),z&1)
            self.assertEqual(int(v[10]<100),(z&2)//2)
            self.assertEqual(int(v[3]>0),(z&4)//4)
        np.testing.assert_array_equal(x.params('M_S2')['obs'][:13],s2.parameters('strong')['obs'])
    def test_replay(self):
        i=16320;env=sim.environment(x.LIB);start=sim.inputs(i)
        for tag in ('M_truth','Y_truth','M_S2'):
            a,z,e,r=sim.run(env,start,i,.9,terrain='grip16' if tag!='M_S2'else 'hard',
                map_params=x.o.PROTO['media']['grip16'] if tag!='M_S2'else None,
                offset=-.018,route=0,n=1980,**x.params(tag))
            if tag=='Y_truth':f=x.folder('Y')/y.job(i,0)/'grip16_5.npz'
            elif tag=='M_S2':f=x.folder('S2')/s2.job('sensor',i,2)/'strong_9_0_hard.npz'
            else:f=x.p.OW/x.o.job('surface',i,2)/'v09_t0_grip16.npz'
            with np.load(f)as m:np.testing.assert_array_equal(m['command'][:1980],z[:,37:49])
            self.assertEqual(e.shape,(1980,240))
    def test_fresh_handoff_and_direction(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        def row(*args):yield 'Y_S2',7,'grip16',.9,2000
        with TemporaryDirectory(dir=x.W)as tmp:
            i=16448;root=Path(tmp)
            d=root/x.entry(i);d.mkdir()
            q,v=sim.inputs(16320)
            np.savez(d/'integration.npz',q0=q,state=v)
            with patch.object(x,'W',root),patch.object(x,'rows',row),patch.object(x.s,'get',return_value=dict(entered=True,state=sha(d/'integration.npz'))):
                z=x.trial(d,'transfer',i)
                self.assertEqual(z['arms'][0]['sense'],3)
                self.assertTrue(z['arms'][0]['selected_y'])
                json.dumps(z,allow_nan=False)
