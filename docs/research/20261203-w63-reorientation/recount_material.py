"""Recount original W63 coupons and compute a stated, force-controlled protocol.

No robot, policy, QP, or heldout material is loaded. No model parameters change.
All numbers are model computations, not measurements of a real foam or soil.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def stats(a):
    a = np.asarray(a, dtype=float)
    return {"minimum": float(a.min()), "median": float(np.median(a)),
            "maximum": float(a.max())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--columns", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from tm02.s1_material import ReferenceColumns
    manifest_path = args.repo / "experiments/terrain_memory/w63/materials.json"
    manifest = json.loads(manifest_path.read_text())
    selected = [(split, r) for split in ("train", "development")
                for r in manifest["splits"][split]]
    coupon = []
    for split, row in selected:
        folder = args.columns / f'a-columns-{row["id"]}'
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt["parameter_sha256"] != row["sha256"]:
            raise ValueError("Coupon parameters differ from registered material: " + str(row["id"]))
        with np.load(folder / "columns.npz", allow_pickle=False) as d:
            coupon.append({"material": row["id"], "split": split,
                "file_sha256": hashlib.sha256((folder / "columns.npz").read_bytes()).hexdigest(),
                "force_peak_N": stats(d["force_N"].max(axis=1)),
                "max_imposed_depth_mm": stats(d["strain"].max(axis=1) * 50.),
                "free_depth_mm": {str(float(gap)): stats(d["free_depth_m"][:, i] * 1000.)
                    for i, gap in enumerate(d["recovery_gaps_s"])},
                "paths": int(d["force_N"].shape[0]),
                "receipt": receipt})

    dt = .002
    force = np.asarray([50., 100., 150.])
    # Match the model's 1e6 MPa conversion * gamma=.025 * sole area=.001 m^2.
    stress = -force / (1e6 * .025 * .001)
    load_times = (.02, .1, .25, .5, 1.)
    gaps = (.5, 1., 2., 4., 7., 8., 12.)

    def compute(item):
        split, row = item
        law = ReferenceColumns(row["parameters"])
        normal = np.column_stack((stress, np.zeros_like(stress)))
        e0 = np.linalg.solve(law.ct, normal.T).T
        einf = np.linalg.solve(law.ce, normal.T).T
        e = np.zeros((3, 2)); q = e.copy()
        loaded = {}; maximum_strain = float(np.abs(e0).max()); maximum_residual = 0.
        for step in range(1, round(1. / dt) + 1):
            e, q, _, res = law.step(e, q, stress, dt, np.zeros(3, bool))
            maximum_strain = max(maximum_strain, float(np.abs(e).max()))
            maximum_residual = max(maximum_residual, float(np.max(res)))
            if step in {round(t / dt) for t in load_times}:
                loaded[str(round(step * dt, 6))] = (-50. * e[:, 0]).tolist()
        # Instantaneous zero-stress elastic rebound, without advancing time.
        e = q @ law.free_map.T
        residual0 = -50. * e[:, 0]
        recovery = {"0+": residual0.tolist()}
        for step in range(1, round(max(gaps) / dt) + 1):
            e, q, _, res = law.step(e, q, np.zeros(3), dt, np.zeros(3, bool))
            maximum_strain = max(maximum_strain, float(np.abs(e).max()))
            maximum_residual = max(maximum_residual, float(np.max(res)))
            if step in {round(t / dt) for t in gaps}:
                recovery[str(round(step * dt, 6))] = (-50. * e[:, 0]).tolist()
        free_rates = np.linalg.eigvals(np.linalg.solve(law.v, law.co @ (np.eye(2) - law.free_map)))
        return {"material": row["id"], "split": split, "parameter_sha256": row["sha256"],
            "force_N": force.tolist(), "instantaneous_depth_mm": (-50. * e0[:, 0]).tolist(),
            "equilibrium_depth_mm": (-50. * einf[:, 0]).tolist(),
            "loaded_depth_mm": loaded, "unloaded_residual_depth_mm": recovery,
            "small_stress_free_tau_s": sorted((1. / free_rates).tolist()),
            "max_principal_strain_during_integration": maximum_strain,
            "max_equilibrium_principal_strain": float(np.abs(einf).max()),
            "max_newton_equation_residual_MPa": maximum_residual,
            "within_original_2pct_domain": bool(max(maximum_strain, np.abs(einf).max()) <= .02),
            "scalar_column_steps": 3 * (round(1. / dt) + round(max(gaps) / dt))}

    with ThreadPoolExecutor(max_workers=3) as pool:
        calculations = list(pool.map(compute, selected))
    summary = {}
    for split in ("train", "development", "combined"):
        rows = [r for r in calculations if split == "combined" or r["split"] == split]
        summary[split] = {str(int(f)): {
            "instantaneous_depth_mm": stats([r["instantaneous_depth_mm"][i] for r in rows]),
            "one_second_loaded_depth_mm": stats([r["loaded_depth_mm"]["1.0"][i] for r in rows]),
            "equilibrium_depth_mm": stats([r["equilibrium_depth_mm"][i] for r in rows]),
            "unloaded_residual_depth_mm": {g: stats([r["unloaded_residual_depth_mm"][g][i] for r in rows])
                for g in rows[0]["unloaded_residual_depth_mm"]}}
            for i, f in enumerate(force)}
    output = {"kind": "model_material_diagnostic_not_robot_or_real_specimen",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip(),
        "material_source_sha256": {name: hashlib.sha256((args.repo / name).read_bytes()).hexdigest()
            for name in ("src/tm02/s1_material.py", "src/tm02/reference.py")},
        "material_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "protocol": {"force_N": force.tolist(), "load": "step from virgin to constant normal force for 1 second",
            "unload": "instantaneous zero-stress rebound then continuous zero normal stress recovery",
            "dt_s": dt, "layer_thickness_m": .05, "gamma": .025, "sole_area_m2": .001,
            "lateral_stress": 0., "parameter_source": str(manifest_path.relative_to(args.repo)),
            "domain": "unchanged |strain| <= 0.02; all trial/equilibrium points checked",
            "heldout_materials_evaluated": 0, "robot_steps": 0, "training_used": 0,
            "new_scalar_column_steps": sum(r["scalar_column_steps"] for r in calculations),
            "limits": ["Uniform representative column loading, not articulated touchdown or gait.",
                "1 second constant load is a declared diagnostic, not an estimate of actual stance duration.",
                "Implicit Euler at 2 ms; late residuals near solver tolerance are not metrology predictions.",
                "No task-value upper bound follows from deformation alone."]},
        "recounted_original_coupons": coupon, "force_controlled_calculations": calculations,
        "force_controlled_summary": summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"out": str(args.out), "steps": output["protocol"]["new_scalar_column_steps"],
        "all_within_domain": all(r["within_original_2pct_domain"] for r in calculations),
        "summary": summary["combined"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
