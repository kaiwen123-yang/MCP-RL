from . import v3
import unittest,json,numpy as np
from tempfile import TemporaryDirectory
from pathlib import Path
class GridTest(unittest.TestCase):
    def test_tasks(self):
        v3.await_inputs(v3.binding())
        rows,_=v3.load()
        self.assertEqual((len(rows),sum(x['positions']for x in rows.values())),(49,576))
    def test_contact(self):
        with TemporaryDirectory(dir=v3.W)as tmp:
            v=v3.physical(Path(tmp),16200,[3])
            self.assertTrue(all(a['valid']for a in v['rows']))
            self.assertEqual(sum(a['matched']for a in v['rows']),2)
            self.assertTrue(all(not a['error_mean_N']for a in v['rows']if a['refinement']==4))
            expanded=[dict(a,parent=i,field=h) for i in v3.j2.IDS for h in (2,3) for a in v['rows']]
            output=v3.summarize(expanded)
            self.assertEqual(output['references'],192)
            json.dumps(output,allow_nan=False)
    def test_grid_inputs(self):
        model=v3.env()
        with self.assertRaises(ValueError):
            v3.run_grid(model,None,np.zeros((80,12)),None,2,0.,1,8,3)
