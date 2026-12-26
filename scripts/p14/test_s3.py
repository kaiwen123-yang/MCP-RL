from . import s3,s3_fit as fit
import numpy as np,unittest,json
from pathlib import Path
from tempfile import TemporaryDirectory
class SupportPrediction(unittest.TestCase):
    def test_clock(self):
        y=np.array([[60.,60,60,60]]*6);y[1,3]=0.
        r=fit.labels(y)
        np.testing.assert_array_equal(r[:,0],[0,0,1,1])
        np.testing.assert_array_equal(r[:,1],np.ones(4))
        a=np.arange(72.).reshape(6,12);b=np.arange(96.).reshape(6,16)
        original=fit.inputs(a,b)
        a[4:]+=25;b[4:]-=31
        np.testing.assert_array_equal(original[:2],fit.inputs(a,b)[:2])
        a[:,8:]+=1e4;b[:,14:]+=1e4
        np.testing.assert_array_equal(original[:2],fit.inputs(a,b)[:2])
    def test_assignments(self):
        s3.await_inputs(s3.binding())
        rows,_=s3.load()
        self.assertEqual((len(rows),sum(r['positions']for r in rows.values())),(37,2928))
        self.assertEqual(sum(len(list(s3.settings(i)))for i in s3.TEST),416)
        self.assertEqual(sum(len(list(s3.settings(i)))for i in s3.DEV),72)
        for cal in [True,False]:
            keys=list(fit.subjects(cal))
            self.assertEqual(len(keys),16 if cal else 40)
    def test_exported_models_and_outputs(self):
        rng=np.random.default_rng(1226)
        x=rng.normal(24,12,(900,48)).astype('f4')
        y=(x[:,0:2]>24).astype('f4')
        env=s3.sim.environment(s3.LIB)
        state=s3.sim.inputs(16320)
        with TemporaryDirectory(dir=s3.W)as path:
            out=Path(path)
            info=fit.fit(out,262631,device='cpu',train=(x,y,dict(parents=[1])),valid=(x[:100],y[:100],dict(parents=[2])),updates=3)
            self.assertEqual(info['updates'],3)
            models={k:[fit.parameters(out/'model.npz',m)]*3 for k,m in [('linear',2),('net',3)]}
            for method in ('linear','net','veto','norm','fast'):
                row,V,E,R,L=s3.simulate(env,state,16320,method,models,('test','hard',.9,0,250))
                self.assertEqual(E.shape[1],256)
                if method in ('linear','net','veto'):self.assertLess(row['net_parity'],1e-4)
                self.assertEqual(row['sense'],3)
                json.dumps(row,allow_nan=False)
            invalid=s3.params('veto',models,'normal');invalid['obs']=invalid['obs'][:-1]
            with self.assertRaises(ValueError):s3.sim.run(env,state,16320,n=250,**invalid)
    def test_admission(self):
        fake=[]
        for i in s3.DEV:
            for name in s3.CFG['arms']:
                for setting in s3.settings(i):
                    fake.append(dict(variant=name,parent=i,speed=setting[2],success=True,qualified=name=='N',unverified_lifts=0))
        choice=s3.choose(fake)
        self.assertEqual(choice['advance'],['S2','linear','net','N','fast','veto'])
        data=[]
        for i in s3.TEST:
            for name in choice['advance']:
                for k,f,v,r,n in s3.settings(i):
                    part=('wide'if i>=16480 else 'strip')if f!='hard'else k
                    data.append(dict(variant=name,parent=i,speed=v,success=True,qualified=True,unverified_lifts=0,scene=k,
                            terrain=f,route=r,stage=part,stop='',rmse=0,slip_m=0,work_J=0,projection_Nms=0,max_yield_m=0,utility=1.,lift_requests=1))
        summary=s3.summary(data,choice)
        self.assertTrue(all(v['all_pass']for v in summary['engineering'].values()))
        json.dumps(summary,allow_nan=False)
