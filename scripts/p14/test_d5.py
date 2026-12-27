from . import d5 as d
import unittest,json


class SoilCheck(unittest.TestCase):
    def test_panel(self):
        d.await_inputs(d.binding())
        rows,h=d.load()
        self.assertEqual(len(rows),97)
        self.assertEqual(sum(r['positions'] for r in rows.values()),288)
        self.assertEqual(len(set(d.PARENTS)),96)
        self.assertEqual(sum(len(d.tasks(i))for i in d.PARENTS),128)

    def test_deformed_cell(self):
        env=d.w2.sim.environment(d.LIB)
        i=15872
        start=d.d4.initial('W3',d.w3,i)
        task=d.tasks(i)[1]
        for mode in [0,1,2,0]:
            a,*_=d.execute(i,task,mode,env,start)
            print(mode,a['profile'],a['unchanged'],a['first_modified_query'],a['ticks'],a['terminal_body'],flush=True)
            self.assertEqual(a['profile'],'deep')
            self.assertTrue(a['numerical_ok'])
            if mode==0:
                self.assertTrue(a['unchanged'])
                self.assertEqual(a['modified_queries'],0)
            if a['modified_queries']:
                self.assertGreater(a['first_relief'],0.)
                self.assertGreaterEqual(a['matched_prefix'],1)
            json.dumps(a,allow_nan=False)
