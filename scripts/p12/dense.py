"""Causal WBC feedback using previously issued intermediate control ticks."""

from time import perf_counter_ns as clock
import numpy as np
from p07.common import check, put, read
from p09.wbc import feedback_delta, available_tick
from p11.parallel import Parallel
from p11.measure import measure


class Dense(Parallel):
    enabled = False
    draft = None

    def init_returns(self, arm):
        self.enabled = arm in ("parallel", "blocked_return")
        self.packets = []
        self.draft = None

    def record_macro_force(self, row, grf):
        super().record_macro_force(row, grf)
        if not self.enabled or self.preview or not self.feedback_active:
            return
        self.draft = None
        if not self.j6_lifts or self.r2_blocked or not self.ready or self.macro_request[2]:
            return
        old = np.flatnonzero(row["planned_contact"])
        if len(old) != 2 or not np.array_equal(row["planned_contact"], row["observed_contact"]):
            return
        if not (self.confirmed & self.load_bearing)[old].all():
            return
        if not np.array_equal(row["active_wbc_contact"], row["planned_contact"]):
            return
        # Only information from the accepted current WBC. No preview side effect.
        fb = feedback_delta(
            row["mpc_force"],
            row["force"],
            row["predicted_hold_torque"],
            self.model.actuator_forcerange,
            row["mapped_u"],
            self.model.actuator_ctrlrange,
            old,
        )
        self.draft = (self.start_tick, self.j6_lifts, old.tolist(), fb, row["mapped_u"].copy())

    def end_tick(self, *args):
        replanned = self.p9_pending is not None
        super().end_tick(*args)
        if not self.enabled or self.draft is None or args[5] or replanned:
            return
        k, lift, pair, fb, u = self.draft
        check(k == self.start_tick and np.array_equal(u, args[-2]), "ordinary WBC write")
        # Include the work through the actual write. Never insert a packet retroactively.
        cost = clock() - args[0]
        check(cost >= args[4] - args[0] > 0, "clock monotonicity")
        packet = dict(
            tick=int(k),
            lift=int(lift),
            pair=pair,
            delta_N=float(fb["delta_N"]),
            available_tick=int(available_tick(k, cost)),
            age_ns=int(cost),
            source="ordinary",
        )
        self.packets.append(
            dict(
                packet=packet,
                command=u.tolist(),
                margin_Nm=fb["margin_Nm"].tolist(),
                margin_rad=fb["margin_rad"].tolist(),
                excess=fb["planned_minus_solved_N"].tolist(),
            )
        )
        self.p9_returns.append(packet)
        self.draft = None

    def seal_returns(self, folder):
        put(folder / "ordinary.json", self.packets)


def audit(path, row, width, *, senders=("parallel", "blocked_return")):
    entries = read(path / "ordinary.json")
    check(not entries or row["arm"] in senders, "wrong sender")
    packets = []
    a, b = read(path / "result.json")["window"]
    with np.load(path / "signals.npz") as z:
        u = z["applied_ctrl"]
        for r in entries:
            p = r["packet"]
            check(
                p["available_tick"] == available_tick(p["tick"], p["age_ns"])
                and (not packets or p["tick"] > packets[-1]["tick"])
                and 0 <= p["tick"] - a < len(u)
                and np.array_equal(u[p["tick"] - a], r["command"]),
                "packet lineage",
            )
            stress = (
                np.array(r["excess"])
                + 4 * np.maximum(0, 1 - np.array(r["margin_Nm"]) / 2)
                + 4 * np.maximum(0, 1 - np.array(r["margin_rad"]) / 0.04)
            )
            check(p["delta_N"] == np.clip(0.35 * (stress[0] - stress[1]), -4, 4), "rebuilt return")
            packets.append(p)
    result = measure(path, row, width, packets)
    import json

    records = [json.loads(l) for l in (path / "p9-feedback.jsonl").read_text().splitlines()]
    got = [v for v in records if (v["received"] or {}).get("source") == "ordinary"]
    changed = [
        v for v in got if v["applied"] and v["selected"] == 2 and v["initial"]["mapped"] != v["mapped"]
    ]
    result.update(
        ordinary=len(entries),
        ordinary_timely=sum(p["age_ns"] <= 40_000_000 for p in packets),
        ordinary_received=len(got),
        ordinary_changed=len(changed),
        ordinary_changed_full20=sum(v["sense_to_port_ns"] <= 20_000_000 for v in changed),
    )
    return result
