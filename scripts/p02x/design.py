"""Compile the design, never report a row as a measurement."""
import hashlib
import itertools
import json
from pathlib import Path

POLICIES = ("blind", "geometry_age", "load_map", "oracle")
SOILS = ["soil_A", "soil_B", "soil_C"]  # slots pending provenance and calibration
PAIRS = ["630801-63091", "630801-63092", "630802-63091", "630803-63092"]
HISTORIES = ["virgin", "compacted", "positive_shear", "negative_shear"]
TARGETS = ["centre", "rim", "neighbor", "virgin_lane"]
GAPS_MS = [400, 900, 1800, 4000]
H = ["loaded", "fresh"]
CASES = {
    "L1": (SOILS, HISTORIES, GAPS_MS, TARGETS, [60, 100]),
    "L3": (SOILS, HISTORIES, GAPS_MS, TARGETS, range(8)),
    "L4": (["rigid", "TM02", "TM-P"], PAIRS, H, TARGETS, [0,1,2], [0,-20,20,-40,40]),
    "L5_noise": (PAIRS, H, range(8)),
    "L5_eval": (SOILS, range(8), range(8), POLICIES)
}


def block(soil, index):
    if soil not in SOILS or index not in range(8):
        raise ValueError("out of design")
    # A shared scenario and RNG stream across the four arms. Pre-assign each parent twice.
    return [dict(soil=soil, block=index, scenario=j, parent=PAIRS[j%4],
                 crn_seed=10000*(1+SOILS.index(soil))+index*8+j, policy=k)
            for j,k in itertools.product(range(8), POLICIES)]


def compile_design():
    out = {}
    for label, axes in CASES.items():
        data = list(itertools.product(*axes))
        if len(data) != len(set(data)):
            raise ValueError("duplicate case")
        out[label] = dict(count=len(data), digest=hashlib.sha256(
            json.dumps(data,separators=(",",":")).encode()).hexdigest())
    return dict(ok=True, registered_slots=out, physical_runs=0,
                status="design_only", matched_quartets=out["L5_eval"]["count"]//4)


if __name__ == "__main__":
    print(json.dumps(compile_design(),allow_nan=False))
