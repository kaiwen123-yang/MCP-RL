from . import opening_panels as h
import unittest


def record(i,ok,k='clean',v='short',phase=False,speed=.9):
    return dict(parent=i,profile='normal',input_sha=str(i),qualified=ok,completed=ok or phase,
                ctrl_hash=('U'if ok else 'V')+str(i),speed=speed,rmse=.005*i if ok else .9,
                failure_joint=not ok and not phase,failure_body=False,before_exposure=False,clock=k,variant=v)


class TestOpening(unittest.TestCase):
    def test_counterfactual(self):
        a=[record(3,False),record(4,True),record(5,True)]
        b=[record(3,True),record(4,False,phase=True),record(5,True)]
        q=h.contrast({},a,b[::-1])
        self.assertEqual([q['gains'],q['losses'],q['common_complete'],q['same_commands']],[1,1,2,1])
        self.assertEqual([q['gained_joint'],q['lost_finished'],q['strict_pp']],[1,1,0])
        self.assertAlmostEqual(q['rmse_delta_median'],.44)
        with self.assertRaises(ValueError):h.contrast({},a,b[:-1])
        with self.assertRaises(ValueError):h.contrast({},a,b+[b[0]])
        b[-1]['input_sha']='other'
        with self.assertRaises(ValueError):h.contrast({},a,b)

    def test_interaction(self):
        rows=[record(8,x=='period',k,x) for k in ['clean','fifo']
              for x in ['short','swing','overlap','period']]
        obj=next(q for q in h.factorial(rows)if q['metric']=='qualified')
        self.assertEqual([obj[k]for k in ['swing_effect','overlap_effect','interaction']],[.5,.5,1.])

    def test_margins(self):
        rows=[record(i,x=='short',k,x) for i in [1,2] for k in ['clean','fifo']for x in ['short','swing']]
        case=[q for q in h.compare('w4',rows) if q['split']=='all']
        self.assertEqual(len(case),4)
        for q in case:self.assertEqual(q['losses'],2 if q['change']=='program'else 0)
