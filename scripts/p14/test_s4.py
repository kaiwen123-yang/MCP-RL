from . import s4
from .common import *
import numpy as np,unittest
class Rate(unittest.TestCase):
    def test_counts(self):
        rows,_=s4.load()
        s4.await_inputs(s4.binding())
        self.assertEqual((len(rows),sum(r['positions']for r in rows.values())),(49,1432))
        self.assertEqual(len(list(s4.conditions(16424))),10)
        self.assertEqual(len(list(s4.conditions(16464))),2)
    def test_interval(self):
        env=s4.sim.environment(s4.LIB)
        i=16464;state=s4.inputs(i);old=s4.before(i)
        case=list(s4.conditions(i))[1]
        for label in ('R5','mean'):
            a,*_=s4.scenario(env,state,i,case,label)
            self.assertEqual(a['ctrl_hash'],old['stress',label]['ctrl_hash'])
        for label in ('R25','R1','R05','E25','E1','E05'):
            a,tr,e,*_=s4.scenario(env,state,i,('normal','hard',1.2,0,180),label)
            self.assertEqual(a['ticks'],180)
            self.assertTrue(np.isfinite(e).all())
        opt=s4.settings('R1','normal');opt['obs'][17]=2
        with self.assertRaises(ValueError):s4.sim.run(env,state,i,n=200,**opt)
    def test_shape(self):
        rows=[]
        for i in s4.IDS:
            src=i in s4.x2.TEST
            for label,f,v,route,n in s4.conditions(i):
                for arm in (s4.CFG['rates']if src else s4.TRANSFER):
                    rows.append(dict(variant=arm,scene=label,terrain=f,parent=i,route=route,speed=v,stop='',success=True,qualified=True,
                        stage=('X2_'if src else 'Z_')+(label if f=='hard'else 'strip'),patch_tick=2,unverified_lifts=0,slip_m=0,
                        lift_requests=2,rmse=0,work_J=0,projection_Nms=0,max_yield_m=0))
        a=s4.summarize(rows);self.assertEqual(a['eligible'],s4.TRANSFER);json.dumps(a,allow_nan=False)
