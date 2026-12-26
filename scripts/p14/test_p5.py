from . import p5,x,o_sim as sim
import unittest,numpy as np,json
class FixedTransfer(unittest.TestCase):
    def test_plan(self):
        p5.await_inputs(p5.binding())
        rows,_=p5.load()
        self.assertEqual((len(rows),sum(r['positions']for r in rows.values())),(49,2160))
        self.assertEqual(len(set(p5.ALL)),36)
        self.assertTrue(16488==min(p5.FRESH) and max(p5.FRESH)<16500)
        self.assertEqual(sum(p5.design(i)['length']==.135 for i in p5.FRESH),6)
        self.assertEqual(set(p5.ARMS),set(['full','natural','retain','combined','base','fixed','shear','always']))
    def test_closed(self):
        env=p5.systems()
        for name in p5.ARMS:
            settings=p5.settings(env,'S2',name)
            self.assertEqual(settings['sense'],3)
            self.assertFalse(settings['hold'])
            if name not in ('shear','always'):
                self.assertTrue(settings['env'][1].restricted_toolkit)
        self.assertEqual(list(p5.settings(env,'S2','full')['policy'][:2]),[700,5])
        start=p5.inputs(16424)
        args=dict(start=start,parent=16424,route=0,n=240)
        a,v,_,_=sim.run(**args,**p5.settings(env,'S2','full'))
        b,z,_,_=sim.run(**args,env=env['continuous'],**x.params('M_S2'))
        np.testing.assert_array_equal(v[:,:49],z[:,:49])
        late=p5.settings(env,'S2','full');late['sense']=0
        with self.assertRaises(Exception):sim.run(**args,**late)
    def test_reporting(self):
        example=[]
        for i in (16427,16490):
            arms=[]
            for j in range(4):
                for mode in ('truth','S2'):
                    for name in p5.ARMS:
                        a=dict(variant=name,parent=i,speed=.9,route=1,terrain=str(j),qualified=name=='full',
                                success=True,consumed=10,patch_tick=5,measured_lag_ms=2,stop='',permission=mode,
                                utility=.5 if name=='full' else .25,rmse=.08,slip_m=.2,work_J=20,projection_Nms=1,max_yield_m=0.)
                        if name=='full':a.update({'first_vs_'+n:10 for n in p5.ARMS})
                        arms.append(a)
            example.append(dict(arms=arms,parent=i,physical=65))
        t=p5.report(example)
        self.assertEqual(t['Z']['S2']['comparisons']['base']['utility']['mean'],.25)
        self.assertEqual(t['fresh']['truth']['comparisons']['always']['metrics']['qualified']['gain'],4)
        json.dumps(t,allow_nan=False)
