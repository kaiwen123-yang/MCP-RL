"""Offline algebra and scheduling checks. Never call a launcher."""
import ast
import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace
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
    def test_precision_boundaries(self):
        s=module("native_precision",["encode"])
        s.update(np=np,require=module("native_continue",["check"])["check"])
        box=np.array([[-2.,-.83776]]*12)
        for i in range(18):
            u=np.full(12,-1.)
            u[8]=box[8,1]
            for _ in range(i):u[8]=np.nextafter(u[8],0.)
            if i==17:
                with self.assertRaises(ValueError):s["encode"](u,np.zeros(12),box)
            else:
                _,v,edits=s["encode"](u,np.zeros(12),box)
                self.assertEqual(v[8],box[8,1])
                if i:self.assertEqual(edits[0]["ulps"],i)
        u[8]=box[8,1]
        bias=np.zeros(12);bias[8]=1.e-16
        with self.assertRaises(ValueError):s["encode"](u,bias,box)
    def test_revision_identity(self):
        b=module("native_continue",["plan","key","check"])
        b.update(ROOT=Path("new"),P2_SHA="old",PILOTS=(0,15),REVIEW="review")
        s=module("native_continue_r",["revised_plan"])
        s.update(base=SimpleNamespace(**b,OUT=Path("new/work/p04")),REVIEW_R="reviewR")
        graph=s["revised_plan"](Path("old"),"new")
        self.assertEqual({k for k,t in graph.items() if t["external"]},{"P04-dev-P2-00","P04-dev-P2-15"})
        self.assertEqual({k for k,t in graph.items() if t["module"]=="p04.native_p2r"},
                         {f"P04-dev-P2R-{i:02d}" for i in range(1,15)})
        self.assertEqual(graph["reviewR"]["args"],["P2R",str(Path("new/work/p04/P2R")),
                                                     "reviewR",str(Path("old/work/p04/P2"))])
    def test_retired_c_never_blocks_others(self):
        b,d=fixture()
        s=module("native_continue_r",["revised_decision"])
        s.update(base=SimpleNamespace(**b))
        d.update(spec=dict(parent=0),active="short_brake-"+b["C"],status="reconcile",rows={})
        d["checks"]={}
        result=s["revised_decision"]([d,d])
        self.assertEqual(result["stopped_arms"],[b["C"]])
        self.assertEqual(result["kept_p2_per_parent"],16)
        self.assertEqual(result["kept_p2b_per_parent"],4)
        for k,v in d["effects"].items():
            if k.endswith((b["S"],b["N"])):v["metrics"]["applied_ctrl"]["max_abs"]=0.
        reduced=s["revised_decision"]([d,d])
        self.assertEqual((reduced["kept_p2_per_parent"],reduced["kept_p4_per_parent"]),(12,0))
    def test_go_scope_and_rollback(self):
        code=ast.parse(Path(__file__).with_name("native_p2r.py").read_text())
        cls=next(n for n in code.body if isinstance(n,ast.ClassDef) and n.name=="Revised")
        cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ("replan","_forecast_events")]
        code.body=[cls]
        class Base:
            def replan(self,t,*args):return self._forecast_events(t,None,None,None)
            def _forecast_events(self,*args):return self.next_liftoff
        s=dict(pilot=SimpleNamespace(Coupled=Base),GO="go_only",tick=lambda t:round(t*500))
        exec(compile(code,"model","exec"),s)
        obj=s["Revised"]();obj.go_edits=[];obj.r2_method="go_only";obj.r2_blocked=True
        obj.w62_mode=None;obj.next_liftoff=1.07
        self.assertEqual(obj.replan(1,None,None,None),1.072)
        self.assertEqual(obj.next_liftoff,1.07)
        obj.w62_mode=0
        self.assertEqual(obj.replan(1,None,None,None),1.07)
        obj.w62_mode=None;obj.r2_blocked=False
        self.assertEqual(obj.replan(1,None,None,None),1.07)
        self.assertEqual(len(obj.go_edits),1)
    def test_old_hold_and_own_leases(self):
        b=module("native_continue",["key","check"])
        t=dict(job="P04-dev-P2R-01",runtime="current",command=["python","-B","-u","-m","p04.native_p2r","1"])
        base=SimpleNamespace(**b,JOBS=Path("jobs"),OUT=Path("current/work/p04"),ROOT=Path("current"),
                            read=lambda f:t,stamp=lambda root:"frozen")
        s=module("native_continue_r",["legacy_guard"])
        s.update(base=base,PILOT_TREE=Path("pilot"),RETIRED=Path("retired"),OLD_QUEUE=Path("old"))
        def exists(f):return str(f).endswith("HOLD") or f.name==t["job"]+".json"
        with patch.object(Path,"is_file",exists),patch.object(Path,"exists",exists),patch.object(Path,"read_text",return_value="frozen"):
            s["legacy_guard"](Path("pilot"))
            t["runtime"]="foreign"
            with self.assertRaises(ValueError):s["legacy_guard"](Path("pilot"))
        with patch.object(Path,"is_file",return_value=False):
            with self.assertRaises(ValueError):s["legacy_guard"](Path("pilot"))
    def test_branch_local_refusal_only(self):
        s=module("native_p2r",["isolate"])
        fixture=module("native_precision",["encode"])
        fixture.update(np=np,require=module("native_continue",["check"])["check"])
        u=np.full(12,-1.);u[2]=-.83776+1e-8
        item=dict(mapped=u,raw=u,bounds=np.array([[-2.,-.83776]]*12))
        s.update(p=SimpleNamespace(read=lambda path:item),np=np,encode=fixture["encode"],
            isolated_port=lambda *args:True,verify=lambda *args:None)
        args=({},Path("test/arm"),dict(arm="guard",duration="short_brake"))
        self.assertTrue(s["isolate"](*args))
        s.update(verify=lambda *args:"causal_prefix_mismatch")
        self.assertFalse(s["isolate"](*args))
        s.update(verify=lambda *args:None)
        u[2]=-.8377599999999998
        self.assertFalse(s["isolate"](*args))
        u[2]=-.83776+1e-8
        s.update(isolated_port=lambda *args:False)
        self.assertFalse(s["isolate"](*args))
    def test_entry_uses_first_complete_prior(self):
        s=module("native_p1",["approach"])
        s.update(np=np,MASKS=dict(rigid=[0]*4),phase=lambda c:"uncommitted")
        v=np.zeros(6);v[0]=.2
        w=SimpleNamespace(ticks=0,stop=False,data=SimpleNamespace(qpos=[.25],qvel=v),
            ctl=SimpleNamespace(w63_runner=SimpleNamespace(pending=False)),
            joint=SimpleNamespace(soft=np.zeros(4)),mission=SimpleNamespace(v=[.215,0.],w=np.zeros(3)))
        def step(_):
            w.ticks+=1
            v[0]=.042939 if w.ticks==65 else .2
        w.step=step
        h,c=s["approach"](w,dict(medium="rigid",route="forward",entry="uncommitted",require_moving_prior=True))
        self.assertEqual(len(h),166)
        self.assertTrue(c["phase"]==1 and min(row[1] for row in h[-100:])>=.05)
if __name__=="__main__":unittest.main()

