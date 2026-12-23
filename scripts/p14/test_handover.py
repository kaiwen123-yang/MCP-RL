"""Regression tests for the metered continuation; never issue or modify tickets."""
import unittest
from . import r,u,b,budgets as m
from unittest.mock import patch

class TestHandover(unittest.TestCase):
    def test_one_owner(self):
        rows=u.build()
        previous=r.build()
        self.assertEqual(set(rows)-{u.BRIDGE,u.SUMMARY},{u.rename(k)for k in previous if k not in u.INHERITED})
        self.assertEqual(1866,sum(x['positions']for x in rows.values()))
        self.assertEqual(1920,39+sum(previous[k]['positions']for k in u.INHERITED)+1866)
        for k,prior in previous.items():
            if k in u.INHERITED:continue
            new=rows[u.rename(k)]
            for field in ('kind','args','positions'):self.assertEqual(prior[field],new[field])
            self.assertEqual(new['cost'][0],prior['cost'][0])
            self.assertEqual(new['cost'][2:],prior['cost'][2:])
            self.assertTrue(all(u.rename(x)in new['needs']for x in prior['needs'] if x not in u.INHERITED))
            if set(prior['needs'])&(u.INHERITED-{r.PROOF}):self.assertIn(u.BRIDGE,new['needs'])
            if k not in r.FIRST:self.assertIn(u.GATE,new['needs'])
        self.assertTrue(set(rows[u.GATE]['needs'])==u.EARLY-{u.GATE})

    def test_unready(self):
        rows=u.build()
        tasks={k:dict(stage='new')for k in rows}
        with patch.object(u,'held',return_value={k:dict(stage='running')for k in u.INHERITED}):
            self.assertFalse(u.admit(rows[u.BRIDGE],[],tasks,rows))
            self.assertFalse(u.admit(rows[u.GATE],[],tasks,rows))
            self.assertFalse(u.admit(rows[u.PREFIX+'control-02-14112-0'],[],tasks,rows))

    def test_conservative(self):
        for tag,(cold,minimum) in m.BANDS.items():
            self.assertEqual(m.amount(tag,None),cold)
            for peak in [1,100000,1150000,1642000,3150000]:
                req=m.amount(tag,peak)
                self.assertGreaterEqual(req,minimum)
                self.assertGreaterEqual(req,1.5*peak/1048576+.375)

    def test_logical(self):
        rows=u.build()
        for k,row in rows.items():
            sized=m.sized(row,None)
            self.assertEqual(row['cost'],sized['cost'])
            self.assertEqual(sized,m.sized(sized,None))
        self.assertEqual(u.EARLY&{u.rename(k)for k in u.INHERITED},set())
if __name__=='__main__':unittest.main()
