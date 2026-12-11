import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import resident as r
from . import design
from .audit import flight, opportunities


class Checks(unittest.TestCase):
    def test_lease(self):
        self.assertEqual(sum(r.CPU),23)
        self.assertEqual(sum(r.GPU),84)
        self.assertEqual(r.OLD,Path("/root/autodl-tmp/MCP-RL-p01-runtime"))
        t=r.graph()["L1_dx1_w16"]
        self.assertFalse(r.eligible(t,{},48*1024-1))
        self.assertTrue(r.eligible(t,{},48*1024))

    def test_deps(self):
        t=r.graph()["L1_M1"]
        self.assertEqual(len(t["after"]),9)
        rows={k:dict(state="done",passed=True) for k in t["after"]}
        self.assertTrue(r.eligible(t,rows,0))
        t["gate"]=t["after"]
        rows[t["gate"][0]]["passed"]=False
        self.assertFalse(r.eligible(t,rows,0))
        self.assertTrue(r.eligible(r.graph()["L7_last_hold"],rows,0))

    def test_retry(self):
        for n in range(1,7):
            self.assertEqual(r.decision("publish",n,False),"retry" if n<=5 else "issue")
            self.assertEqual(r.decision("science",n,False),"issue")

    def test_orphans(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r,"DATA",Path(tmp)):
            tasks=r.graph()
            k="L2_cycle"
            row=dict(state="running",attempt=1,pid=os.getpid())
            r.recover(tasks,{k:row},1)
            self.assertEqual(row["state"],"running")
            r.put(Path(tmp)/(k+".json"),dict(ok=True))
            sha=hashlib.sha256((Path(tmp)/(k+".json")).read_bytes()).hexdigest()
            r.put(r.result_path(k,1),dict(success=True,sha256=sha))
            r.recover(tasks,{k:row},2)
            self.assertEqual(row["state"],"done")
            row=dict(state="running",attempt=2)
            r.recover(tasks,{k:row},3)
            self.assertEqual(row["state"],"issue")

    def test_design(self):
        d=design.compile_design()
        self.assertEqual([v["count"] for v in d["registered_slots"].values()],[384,1536,1440,64,768])
        self.assertEqual(len(set(x["crn_seed"] for x in design.block("soil_A",7))),8)
        with self.assertRaises(ValueError):
            design.block("soil_A",8)

    def test_offline(self):
        self.assertAlmostEqual(opportunities()["0+1+3"]["equal_material_pct"],.02872903)
        x=flight()
        self.assertLess(x["qdd_z_m_s2"]["maximum"],x["required_semi_implicit_az_m_s2"])
        self.assertAlmostEqual(x["max_sum_fz_N"]["maximum"],0)


    def test_chain_auto(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r,"PLAN",Path(tmp)):
            r.put(Path(tmp)/"chains.json",[dict(id="series",lane=5,module="demo",args=[],
                    prerequisites=["L1_M1"],blocks=8,cores=1,gpu=False)])
            tasks=r.graph()
            self.assertEqual(tasks["series_b0"]["gate"],["L1_M1"])
            self.assertEqual(tasks["series_b7"]["after"],["series_b6"])
            self.assertFalse(r.eligible(tasks["series_b7"],{"series_b6":dict(state="done",passed=False)},9999))
            self.assertTrue(r.eligible(tasks["series_b7"],{"series_b6":dict(state="done",passed=True)},9999))

    def test_trial_worker(self):
        # Real subprocess and terminal receipt. Replace only the external lease and git identity.
        import subprocess
        launch=subprocess.call
        with tempfile.TemporaryDirectory() as tmp, patch.object(r,"DATA",Path(tmp)), \
                patch.object(r,"POOL",Path(tmp)),patch.object(r,"head",return_value="dev"), \
                patch.object(r.sp,"check_output",return_value=b""):
            r.put(r.DATA/"capacity.json",dict(spare_gpu_mib=8192))
            t=r.graph()
            k="L5_cases"
            r.put(r.DATA/"graph.json",dict(sha="dev",hash="abcdef123456",tasks=t))
            def mock_lease(cmd,**kwargs):
                self.assertIn("p02x-abcdef123456-L5_cases-1",cmd)
                return launch(cmd[cmd.index("--")+1:],env=dict(os.environ,PYTHONPATH=str(r.ROOT/"scripts")),**kwargs)
            with patch.object(r.sp,"call",side_effect=mock_lease):
                r.worker(k,1)
            state={k:dict(state="running",attempt=1)}
            r.recover(t,state,1)
            self.assertEqual(state[k]["state"],"done")
            self.assertEqual(r.read(r.DATA/(k+".json"))["physical_runs"],0)
            (r.DATA/(k+".json")).write_text("{}")
            state[k].update(state="running")
            r.recover(t,state,2)
            self.assertEqual(state[k]["state"],"issue")
