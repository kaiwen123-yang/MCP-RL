from . import z3
import numpy as np,unittest,json
class PolicyTransfer(unittest.TestCase):
    def test_design(self):
        z3.await_inputs(z3.binding());rows,_=z3.load()
        self.assertEqual((len(rows),sum(x['positions']for x in rows.values())),(25,792))
    def test_sham_and_coupling(self):
        d,bank,cfg,run=z3.inputs(16441)
        for h,n in [(0,'return'),(1,'M'),(2,'return'),(2,'screen')]:
            r,tr,e,q=run(h,next(w for w in cfg if w[0]==n))
            if h<2:
                self.assertEqual(r['ctrl_hash'],bank[h,n]['ctrl_hash'])
                self.assertEqual(r['inner_solves'],0)
            else:
                self.assertGreater(r['inner_solves'],0)
                self.assertLess(r['rate_error'],1.e-5)
                self.assertTrue(r['aligned'])
                self.assertLess(r['score_parity'],.002)
            self.assertEqual(len(r['actuator_review']),6)
            json.dumps(r,allow_nan=False)
    def test_contrasts(self):
        data=[]
        for i in z3.z.PARENTS:
            d=z3.p5.original(z3.z.job(i))
            for a in d['arms']:
                a.update(borrowed=a['field']<2,rate_error=0.,old_pre=a['pre'],old_post=a['post'],old_score=a['qualified'])
            data.append(dict(arms=d['arms'],identity=True,physical=33))
        row=z3.report(data)
        self.assertEqual(row['changed_only']['return-screen']['model_interaction']['mean'],0.)
        self.assertEqual(row['original_design']['methods']['return']['qualified'],62)
        json.dumps(row,allow_nan=False)
