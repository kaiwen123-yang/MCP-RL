"""Check exactly which inputs reach each payload, not just the dispatch graph."""
import unittest
from unittest.mock import patch
from . import b,r,u,audit

class Inputs(unittest.TestCase):
    def test_frozen_pilot_payloads(self):
        pilot=b.build()
        for plan in (r,u):
            rows=plan.build()
            for key,v in pilot.items():
                if v['kind']=='control':continue
                new=lambda k:k.replace(b.PREFIX,plan.PREFIX)
                job=rows[new(key)]
                expected=list(map(new,v['needs']))
                self.assertEqual(job['needs'],[plan.GATE,*expected])
                with patch.object(audit,'packets',side_effect=lambda out,x:x), \
                     patch.object(audit,'report',side_effect=lambda out,stage,x:x):
                    if v['kind']!='summary':
                        self.assertEqual(b.run_pilot(None,job,gate=plan.GATE),expected)
                    else:
                        self.assertEqual(b.payload(job,plan.GATE)['needs'],expected)
                for bad in (expected,[plan.GATE,*expected[:-1]],[plan.GATE,plan.GATE,*expected],
                            [plan.GATE,*expected,expected[0]]):
                    with self.assertRaises(ValueError):
                        b.payload(dict(job,needs=bad),plan.GATE)
                self.assertEqual(job['needs'],[plan.GATE,*expected])

if __name__=='__main__':unittest.main()
