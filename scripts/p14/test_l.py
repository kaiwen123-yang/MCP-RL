import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from . import l
from p12 import engine
from .l_stride import reshape,value,interval
class TestStride(unittest.TestCase):
    def test_continuity(self):
        for fast in (False,True):
            for v in (.2,.5,.9,1.2):
                duration=interval([v,0.],fast)
                s=dict(landing=np.array([.2,.12,.022]))
                begin=np.array([.01,.07,.024]);vel=np.array([.023,.05,.04])
                reshape(s,begin,vel,np.array([-.06,.01]),.7,duration,.025)
                np.testing.assert_allclose(value(s,.7)[0],begin,atol=1e-9)
                np.testing.assert_allclose(value(s,.7)[1],vel,atol=1e-9)
                np.testing.assert_allclose(value(s,s['end'])[0],s['landing'],atol=1e-9)
                np.testing.assert_allclose(value(s,s['end'])[1],np.zeros(3),atol=1e-9)
                for a,b in zip(value(s,s['apex']-1e-11),value(s,s['apex']+1e-11)):
                    np.testing.assert_allclose(a,b,atol=3e-6)
    def test_queue(self):
        rows,stamp=l.load();tasks={n:dict(stage='new')for n in rows}
        self.assertEqual(sum(v['positions']for v in rows.values()),72)
        with patch.object(engine,'plan',l,create=True),patch.object(engine,'start_job',return_value=SimpleNamespace(pid=1)),patch.object(engine,'holds',return_value=[]),patch.object(engine,'frozen',return_value='dry'),patch.object(engine,'check_seal'),patch.object(l,'read',return_value=dict(active=['x']*13)):
            for n in range(50):
                active=[]
                engine.submit(rows,tasks,'dry',stamp,{},active,0,170,[],dict(cores=5,io=0,throttled=0))
                self.assertLessEqual(len(active),2)
                if not active:break
                for key in active:tasks[key].update(stage='done',assets=[key])
        self.assertTrue(all(t['stage']=='done'for t in tasks.values()))
