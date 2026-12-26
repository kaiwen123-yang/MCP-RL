from . import v5
import unittest,json
from tempfile import TemporaryDirectory
from pathlib import Path
class Precision(unittest.TestCase):
    def test_definition(self):
        v5.await_inputs(v5.binding());rows,_=v5.load()
        self.assertEqual(len(rows),25)
        r=[dict(key=j,borrowed=False,model=2,cohort='yielding',rate_error=1e-5 if j%3 else 1.01e-5)for j in range(24)]
        x=v5.selected(r,16465)
        self.assertEqual(len(x),9)
        self.assertTrue(all(y['key']%3==0 for y in x[1:]))
    def test_refine(self):
        with TemporaryDirectory(dir=v5.W)as t:
            d=v5.physical(Path(t),16465)
            self.assertTrue(d['arms'])
            for a in d['arms']:
                self.assertGreater(a['old_error'],v5.TOL)
                self.assertLessEqual(a['rate_error'],v5.TOL)
                self.assertGreater(a['extra_iterations'],0)
                if a['first_command'] is not None:self.assertGreaterEqual(a['first_command'],a['first_exceedance'])
            json.dumps(d,allow_nan=False)
