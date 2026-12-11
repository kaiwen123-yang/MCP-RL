"""Local regression cases, no fabricated receipt is exported or accepted as evidence."""
import copy
import hashlib
from pathlib import Path
import unittest

import numpy as np

from . import m1, tmp


class PanelTest(unittest.TestCase):
    def setUp(self):
        digest = hashlib.sha256(Path(__file__).with_name('mpm.py').read_bytes()).hexdigest()
        self.rows = []
        for d, w in sorted(m1.GRID):
            cols = w*44//d
            self.rows.append(dict(dx_mm=d, width_d=w, ok=True, points_per_cell=1,
                                  schema='p02x-dp-probe-v1', diameter_mm=44, depth_d=2,
                                  density_kg_m3=2200., young_Pa=353700., poisson=.3, phi_deg=30,
                                  points=cols**2*(88//d), nodes=(cols+7)**2*(132//d+7),
                                  dt_s=d*1.e-5, substeps=24000//d, dp_projection_checks=3,
                                  stroke_s=.08, wait_s=.04, clearance_m=.008,
                                  max_penetration_relative_to_initial_plane_m=.008, bin_width_s=.0008,
                                  mass_rel_error=0., gravity_impulse_rel_error=0., cfl=.2,
                                  peak_N=[1.,1.], raw_peak_N=[1.,1.], impulse_Ns=[.08,.08],
                                  pause_force_max_N=[0.,0.], curve_N=np.ones((2,100)).tolist(),
                                  loaded=True, source_sha256=digest, device='cpu', warp_version='test'))

    def test_equal(self):
        self.assertTrue(m1.audit(self.rows)['passed'])

    def test_short(self):
        with self.assertRaises(ValueError):
            m1.audit(self.rows[:-1])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            m1.audit(self.rows[:-1]+self.rows[:1])

    def test_mismatch(self):
        for key, value in [('depth_d', 3), ('source_sha256', ''), ('device', 'cuda:0'),
                           ('cfl', float('nan')), ('impulse_Ns', [1.,1.]), ('loaded', False)]:
            rows = copy.deepcopy(self.rows)
            rows[0][key] = value
            with self.assertRaises(ValueError):
                m1.audit(rows)

    def test_raw_spike_only(self):
        self.rows[1]['raw_peak_N'][1] = 1.2
        result = m1.audit(self.rows)
        self.assertTrue(result['ok'])
        self.assertFalse(result['passed'])

    def test_persistent_force(self):
        self.rows[0].update(pause_force_max_N=[0., .05], loaded=False)
        self.assertFalse(m1.audit(self.rows)['passed'])

    def test_units(self):
        self.assertTrue(tmp.selftest()['ok'])
        with self.assertRaises(ValueError):
            tmp.Cells(tmp.ROVER, .2, 1.).step(.005)
        with self.assertRaises(ValueError):
            tmp.redistribute([[.5]], [[1.]])


if __name__ == '__main__':
    unittest.main()
