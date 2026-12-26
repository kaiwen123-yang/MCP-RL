from . import z4,z3
import numpy as np,unittest,json
from .common import *
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
class Recovery(unittest.TestCase):
    def test_plan(self):
        z4.await_inputs(z4.binding());rows,_=z4.load()
        self.assertEqual((len(rows),sum(a['positions']for a in rows.values())),(25,792))
    def test_return_sentinel(self):
        i=16424
        d,bank,cfg,_=z3.inputs(i)
        def inert(h,v):
            prior=bank[h,v[0]]
            a={k:u for k,u in prior.items()if k!='contrasts'}
            return a,np.zeros((5,128)),np.zeros((5,256)),np.zeros((5,3))
        with TemporaryDirectory(dir=z3.W)as tmp,patch.object(z3,'inputs',return_value=(d,bank,cfg,inert)):
            r=z3.control(Path(tmp),i,lambda *args:None)
            self.assertEqual((r['physical'],r['field'],len(r['arms'])),(33,0,64))
            self.assertTrue(r['identity'])
            json.dumps(r,allow_nan=False)
    def test_file_reference(self):
        i=16424;d,bank,cfg,run=z3.inputs(i)
        a,tr,e,r=run(2,cfg[0])
        with TemporaryDirectory(dir=z3.W)as tmp:
            f=Path(tmp)/(a['key']+'.npz')
            z4.provider(i)(f,a,tr,e,r)
            self.assertFalse(f.exists());self.assertTrue(a['legacy_identical'])
            self.assertEqual(a['ctrl_hash'],a['legacy_ctrl_hash'])
