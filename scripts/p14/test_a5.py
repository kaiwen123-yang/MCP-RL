from . import a5 as a
import unittest,numpy as np


class Identifiability(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(9)
        x=rng.normal(size=(48,3,199));x[:,:,99]=0;x[:,:,0:100]=x[:,0:1,0:100]
        y=rng.uniform(size=(48,5));y[:,:2]=y[:,:2]>.5
        y[:9,2]=np.nan
        ok=rng.uniform(size=(48,3))>.25
        return x,y,ok

    def test_graph(self):
        a.await_inputs(a.binding())
        rows,_=a.load()
        self.assertEqual(len(rows),10)
        self.assertEqual(set(rows[a.FIT]['needs']),set(a.groupkey(i)for i in a.blocks(a.TRAIN)))
        self.assertTrue(all(rows[a.groupkey(i)]['needs']==[a.FIT]for i in a.blocks(a.VAL)))
        self.assertFalse(any(q['positions']for q in rows.values()))

    def test_hidden(self):
        x,y,ok=self.fixture()
        ps,count=a.fit_models(x,y,ok)
        rec,mean=a.readout(ps,x,ok)
        self.assertEqual(count['r0y2_'],39)
        self.assertTrue(np.isfinite(rec).all())
        self.assertTrue(np.max(rec[:,:,:,:2])<=1.)
        for j in range(3):np.testing.assert_array_equal(rec[~ok[:,j],:,j+1],rec[~ok[:,j],:,0])
        # Selected arm information must not alter any other prediction.
        more=x.copy();more[:,2,100:196]=1.e3
        new,_=a.readout(ps,more,ok)
        np.testing.assert_array_equal(rec[:,:,:3],new[:,:,:3])
        choice,newcounts=a.fit_models(more,y,ok)
        for k in ps:
            if k[:2]!='r3':np.testing.assert_array_equal(choice[k],ps[k])
        bad=x.copy();bad[2,1,13]=8
        with self.assertRaises(ValueError):a.fit_models(bad,y,ok)

    def test_no_packet(self):
        x,y,ok=self.fixture()
        ok[:]=False;y[:,4]=np.nan
        p,counts=a.fit_models(x,y,ok)
        rec,mean=a.readout(p,x,ok)
        self.assertIsNone(mean[4]);self.assertTrue(np.isnan(rec[:,:,:,4]).all())
        self.assertTrue(np.all(rec[:,:,1:,:4]==rec[:,:,:1,:4]))

    def test_target_and_primary(self):
        x,y,ok=self.fixture()
        p,_=a.fit_models(x,y,ok);rec,mean=a.readout(p,x,ok)
        rows=[dict(parent=i//4,labels=[float(t)if np.isfinite(t)else None for t in v],
                  natural_exposure=i%3==0,valid=ok[i].tolist())for i,v in enumerate(y)]
        scores,table=a.evaluation(rows,rec,mean)
        pick=[v for v in table if v['block']=='hybrid/log_slip80/all'and v['arm']=='traction'and v['reference']=='passive']
        self.assertEqual(len(pick),1)
        sel={q['receiver']:q['mse']for q in scores if q['group']=='all'and q['target']=='log_slip80'and q['model']=='hybrid'}
        self.assertAlmostEqual(pick[0]['mean'],sel['traction']-sel['passive'])
        self.assertEqual(pick[0]['parents'],10)
