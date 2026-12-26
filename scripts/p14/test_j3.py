from . import j2,j3,v5
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest,numpy as np,json
class FreshTransfer(unittest.TestCase):
    def test_assignment(self):
        j3.await_inputs(j3.binding())
        rows,_=j3.load()
        self.assertEqual((len(rows),sum(v['positions']for v in rows.values())),(73,2664))
        self.assertFalse(set(j2.IDS)&set(j3.IDS))
        self.assertEqual(sum(j3.design(i)['width']==.36 for i in j3.IDS),12)
    def test_coupled_tree(self):
        i=16248;state=j2.sim.inputs(16320)
        d,params=j2.setup(i,state,v5.LIB,j3.design(i))
        a,x0=j2.location(params)
        modes=[]
        for f,b,c in [(0,0,0),(1,0,1),(2,2,1)]:
            v,z,e,r=j2.control(params,f,b,c,**j2.terrain(d,2,x0))
            self.assertTrue(e[-1,185]>0)
            self.assertEqual(e.shape[1],256)
            self.assertEqual(v['sense'],3);modes.append(v['ctrl_hash'])
        self.assertGreater(len(set(modes)),1)
        v,z,e,r=j2.control(params,**j2.terrain(d,0,x0));self.assertEqual(v['ctrl_hash'],a['ctrl_hash'])
        v.update(pre=0,post=0,swing=0,field=0,qualified=True)
        with TemporaryDirectory(dir=j2.W) as tmp:
            data=j3.measure(Path(tmp),i,state,dict(spec=d,x0=x0,rows=[v]),[0])
            self.assertEqual((len(data['arms']),data['physical']),(10,10))
            json.dumps(data,allow_nan=False)
    def test_summary(self):
        fixed=[];parents=[]
        for i in j3.IDS:
            terms=[dict(level=k,slot=True,changed=True,shift_ms=0)for k in range(3)]
            tree=[dict(utility=1.,rate_error=0.) for k in range(72)]
            parents.append(dict(parent=i,entered=True,identity=True,paired_parent=True,pairs=terms,rows=tree))
            r=[]
            for stage in ['normal','fifo','slow']:
                for k in range(4):
                    for name in (['base','both']if stage=='fifo'else j3.v4.MODES):
                        r.append(dict(parent=i,field=k,stage=stage,variant=name,scene=str(k),terrain=str(k),approved=True,
                          borrowed=False,speed=.9,route=0,qualified=True,success=True,patch_tick=8,unverified_lifts=0,
                          lift_requests=10,stop='',slip_m=.04,projection_Nms=.1,work_J=89,rmse=.04,max_yield_m=0.,rate_error=0.))
            fixed.append(dict(arms=r))
        out=j3.summarize(parents,fixed)
        self.assertEqual(out['normal']['summary']['both']['n'],96)
        self.assertFalse(out['train']);json.dumps(out,allow_nan=False)
