"""Offline algebra and scheduling checks. Never call a launcher."""
import ast
import copy
import unittest
from pathlib import Path
import numpy as np
from scipy import sparse
from p04.native_minimax import solve_pair

def module(name,selected):
    tree=ast.parse(Path(__file__).with_name(name+".py").read_text())
    tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in selected]
    scope=dict(H="hold_horizon",C="shared_control_two_outcomes",S="stand_restart",N="notice50")
    exec(compile(tree,name,"exec"),scope)
    return scope

def fixture():
    s=module("native_continue",["evidence","check","decision"])
    d=dict(status="complete",p2_issued=20,p4_issued=3,
           checks={k:dict(metrics=dict(ctrl=dict(covered=True,identical=True))) for k in range(20)},
           rows={j:dict(completed=True,inherited_fulfilled=True,hard=dict(bad_ticks=0),input_margin_rad=.1,
                duration="hidden_hold_impulse" if j<11 else "short_brake",pulse_samples=400,lateral_impulse_Ns=1.44,
                coupled_solves=3,worst_row_fraction=.1,distinct_plans=2) for j in range(23)},effects={})
    for key in ("H","C","S","N"):
        for i in range(3 if key=="N" else 4):
            d["effects"][str(i)+"-"+s[key]]=dict(metrics=dict(applied_ctrl=dict(covered=True,max_abs=.001),
                                                              raw_fz=dict(covered=True,max_abs=.01)))
    return s,d

class NativeChecks(unittest.TestCase):
    def test_conflicting_optima_share_first_force(self):
        P=sparse.eye(36,format="csc")
        A=np.zeros((1,36));A[0,[0,24]]=1.
        def qp(s):
            v=np.array([s]);return P,np.zeros(36),sparse.csc_matrix(A),v,v
        def solve(H,q,A,l,u,w):
            h=H.toarray();a=A.toarray()
            z=np.linalg.solve(np.block([[h,a.T],[a,np.zeros((len(l),len(l)))]]),np.r_[-q,l])
            return z[:len(q)],dict(iterations=1,status_val=1)
        x,y,st,r=solve_pair(qp(1.),qp(-1.),1,solve,dict(eps_abs=1e-6,eps_rel=1e-6))
        np.testing.assert_allclose([x[24],y[24],x[0],y[0]],[0,0,1,-1],atol=1.e-10)
        np.testing.assert_array_equal(x[24:],y[24:])
        self.assertLess(r["mixture_gap"],1.e-10)

    def test_pilot_opens(self):
        s,d=fixture()
        self.assertEqual(s["decision"]([d,d])["kept_p2_per_parent"],20)
    def test_missing_control_or_force_stops(self):
        for where in ("applied_ctrl","raw_fz"):
            s,d=fixture()
            for k,z in d["effects"].items():
                if k.endswith(s["H"]):z["metrics"][where]["max_abs"]=0.
            with self.assertRaises(ValueError):s["decision"]([d,d])
    def test_redundant_arms_stop(self):
        s,d=fixture()
        for k,z in d["effects"].items():
            if not k.endswith(s["H"]):z["metrics"]["applied_ctrl"]["max_abs"]=0.
        out=s["decision"]([d,d])
        self.assertEqual((out["kept_p2_per_parent"],out["kept_p4_per_parent"]),(12,0))
    def test_bad_prefix_stops(self):
        s,d=fixture();b=copy.deepcopy(d)
        b["checks"][0]["metrics"]["ctrl"]["identical"]=False
        with self.assertRaises(ValueError):s["decision"]([d,b])
    def test_bad_impulse_stops(self):
        s,d=fixture()
        d["rows"][0]["lateral_impulse_Ns"]=.01
        with self.assertRaises(ValueError):s["decision"]([d,d])
    def test_commitment_stops(self):
        s,d=fixture()
        d["rows"][2]["inherited_fulfilled"]=False
        with self.assertRaises(ValueError):s["decision"]([d,d])
if __name__=="__main__":unittest.main()

