from . import j2
from .common import *
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np,unittest
class EventTree(unittest.TestCase):
    def test_design(self):
        j2.await_inputs(j2.binding())
        rows,_=j2.load()
        self.assertEqual((len(rows),sum(u['positions']for u in rows.values())),(97,3552))
        self.assertFalse(set(j2.IDS)&set(range(16000,16192)))
        d=[j2.design(i)for i in j2.IDS]
        self.assertEqual(sum(v['width']==.36 for v in d),24)
        for k in range(4):self.assertEqual(len(set(v['params'][3][k]for v in d)),48)
    def test_packet(self):
        e=np.arange(200*256,dtype=float).reshape(200,256);r=np.zeros((200,3))
        v=j2.packet(e,r,180,1,91)
        self.assertEqual(len(v),198);self.assertEqual(v[-1],1.)
        e[180:]=1.e7;r[180:]=3.
        for start,end in [(12,32),(35,64),(119,168),(180,200),(208,232),(238,244),(246,256)]:
            e[:,start:end]*=-21.
        np.testing.assert_array_equal(j2.packet(e,r,180,1,91),v)
        self.assertFalse(j2.packet(e,r,-1,0,90).any())
    def test_members(self):
        with TemporaryDirectory(dir=j2.W)as path:
            result=j2.physical(Path(path),16200,j2.sim.inputs(16320),True)
            self.assertTrue(result['identity'])
            self.assertEqual(len(result['pairs']),17)
            self.assertEqual(len(result['rows']),18)
            self.assertEqual(set(r['level']for r in result['pairs']if r['changed']),{0,1,2})
            a=result['rows'][0]
            self.assertLess(a['event'],a['decision']);self.assertGreater(a['swing_tick'],a['decision'])
            json.dumps(result,allow_nan=False)
    def test_gate(self):
        pairs=[dict(level=k,slot=True,changed=True,shift_ms=0)for k in range(3)]
        out=[dict(parent=i,entered=True,pairs=pairs,identity=True,paired_parent=True,
                 rows=[dict(utility=float(h==b))for h,a,b in np.ndindex(4,3,6)])for i in range(48)]
        self.assertTrue(j2.report(out)['permitted'])
        v=dict(out[0],paired_parent=False)
        self.assertFalse(j2.report([v,*out[1:]])['permitted'])
        for group in out:
            for a in group['rows']:a['utility']=1.
        self.assertFalse(j2.report(out)['permitted'])
        json.dumps(j2.report(out),allow_nan=False)
