from . import t4 as m
import unittest,json,tempfile
from pathlib import Path


class Memory(unittest.TestCase):
    def test_dag(self):
        rows,h=m.load()
        self.assertEqual(len(rows),65)
        self.assertEqual(sum(r['positions']for r in rows.values()),512)
        m.await_inputs(m.binding())

    def test_condition(self):
        e=dict(inherited=True,cross=True,approach_distance=.01,idle_s=.2)
        self.assertTrue(m.triggers([e],1))
        self.assertFalse(m.triggers([e],2))
        self.assertTrue(m.triggers([e],3))
        self.assertFalse(m.triggers([dict(e,inherited=False)],1))

    def test_first(self):
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as td:
            rows=m.panel(Path(td),16272,['thin_coupled'])
            print([(r['key'],r['inherited_loaded'],r['modified'],r['first_changed_command'])for r in rows['rows']])
            self.assertEqual(len(rows['rows']),4)
            self.assertTrue(all(v['numerical_ok']for v in rows['rows']))
            self.assertTrue(rows['rows'][0]['bookings']>0)
            self.assertEqual(rows['rows'][0]['modified'],0)
            json.dumps(rows,allow_nan=False)
