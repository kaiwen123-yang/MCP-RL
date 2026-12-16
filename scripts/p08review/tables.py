"""Produce compact public, derived evidence only. All inference is exploratory."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from analysis import effects, load


def csv(x, name):
    x.to_csv(out / (name + ".csv"), index=False, float_format="%.9g", lineterminator="\n")


def dump(x, name):
    (out / (name + ".json")).write_bytes(
        (
            json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2, default=lambda o: o.item())
            + "\n"
        ).encode()
    )


def auc(x, y):
    assert x.notna().all()
    n = int(y.sum())
    if n == 0 or n == len(y):
        return None
    return (x.rank()[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def score(g, name, m, main=True):
    h = g[g["first"] >= g.restart + m // 20] if main else g[g.entered]
    y = h.fall
    s = h["rear" + str(m)] if main else h.rear
    r = {
        "group": name,
        "ms": m,
        "n": len(g),
        "reached": len(h),
        "later_falls": y.sum(),
        "alarms": (s < 0.30).sum(),
        "true_alarm": ((s < 0.30) & y).sum(),
        "false_alarm": ((s < 0.30) & ~y).sum(),
        "auc_low_rear": auc(-s, y),
    }
    if main:
        r.update(
            auc_stop_peak=auc(h.stop_peak, y),
            auc_tilt=auc(h["tilt" + str(m)], y),
            auc_imbalance=auc(h["imb" + str(m)], y),
        )
    return r


def paired(c, p):
    table = []
    ok = c.full & p.full
    risk = (c["first"] >= c.restart + 100) & (p["first"] >= p.restart + 100)
    for key, mask in [
        ("both_reach_2s", risk),
        ("both_full", ok),
        ("both_pass", c.exchange_joint & p.exchange_joint),
        ("late_to_pass", c.fall_late & p.exchange_joint),
        ("both_full_short", ok & (c.condition == "stop_short")),
    ]:
        for metric in (
            "stop_peak",
            "stop_rms",
            "stop_peak50",
            "stop_net_m",
            "discount_front",
            "discount_back",
            "tilt_entry",
            "tilt_release",
            "tilt_r1500",
            "sec1_rear",
            "sec2_rear",
            "sec2_lr",
            "post_switch_at",
            "post_switch_count",
            "sec1_peak",
            "sec1_peak20",
            "sec1_peak40",
            "full_J_m",
            "full_work_J",
            "full_slip_m_per_m",
            "track_mae_m_s",
            "post__ctrl_step",
        ):
            paired = mask & c[metric].notna() & p[metric].notna()
            if paired.sum() != mask.sum():
                continue
            a = c.loc[paired, metric].astype(float)
            b = p.loc[paired, metric].astype(float)
            delta = b - a
            table.append(
                dict(
                    selection=key,
                    metric=metric,
                    n=len(a),
                    coupled_median=a.median(),
                    peak_median=b.median(),
                    delta_median=delta.median(),
                    delta_mean=delta.mean(),
                    peak_higher=sum(delta > 0),
                    **{f"delta_mean_{i}": v for i, v in delta.groupby(c.seed).mean().items()},
                )
            )
    csv(pd.DataFrame(table), "pairs")
    st = pd.crosstab(c.stage, p.stage).reset_index()
    csv(st.rename(columns={"stage": "coupled_vs_peak"}), "transitions")
    report = {k: effects(c, p, k) for k in ["exchange_joint", "fall"]}
    report["stage_priority"] = [
        "pre",
        "wait",
        "early",
        "late",
        "other",
        "entry",
        "settle",
        "speed",
        "progress",
        "position",
        "exchange",
        "pass",
    ]
    report["both_survive"] = {
        "n": ok.sum(),
        "coupled": c[ok].exchange_joint.sum(),
        "peak": p[ok].exchange_joint.sum(),
    }
    both = c.fall & p.fall
    report["both_fall"] = {
        "n": both.sum(),
        "peak_later": (both & (p["first"] > c["first"])).sum(),
        "median_delay_s": 0.02 * (p.loc[both, "first"] - c.loc[both, "first"]).median(),
    }
    for z in (c, p):
        late = z[z.fall_late]
        report[z.arm[0]] = {
            "full": z.full.sum(),
            "passed": z.exchange_joint.sum(),
            "full_miss": (z.full & ~z.exchange_joint).sum(),
            "late": len(late),
            "late_exchange": (late.post_switch_count > 0).sum(),
            "late_rear_unload": (late.loss > 0).sum(),
            "late_reload": (late.reload > 0).sum(),
            "late_both_quiet_and_recovered": ((late.stop_peak <= 0.05) & (late.best >= 11)).sum(),
            "late_min_s": late.failure_from_release_s.min(),
            "late_med_s": late.failure_from_release_s.median(),
            "late_unload_before_tilt": (late.loss_s < late.tip_s).sum(),
            "late_unload_equal_tilt": (late.loss_s == late.tip_s).sum(),
            "tilt_gt15_at_wait_entry": (z.fall_wait & (z.tilt_entry > 15)).sum(),
            "full_exit40": (z.exchange_joint & (z.tilt_end >= 40)).sum(),
            "missed_by_50": (z.full & z.settled & ~z.dense_settled).sum(),
            "three_or_less_over": ((z.stage == "settle") & (z.stop_fast_n <= 3)).sum(),
            "no_speed": (z.full & ~z.speed).sum(),
            "joint": z.joint_limit.sum(),
            "nonfinite": z.nonfinite.sum(),
            "warnings": z.warnings.sum(),
        }
    dump(report, "effects")


def shadow(root, d, df):
    get = lambda n: pd.DataFrame(json.loads(gzip.decompress((root / (n + ".json.gz")).read_bytes())))
    x = json.loads(gzip.decompress((root / "shadow.json.gz").read_bytes()))
    f = pd.DataFrame(x["forks"]).merge(get("menu"), on=["block", "world"], validate="one_to_one")
    u = pd.DataFrame(x["other"])
    assert len(f) == 3456 and len(u) == 23040
    assert (f.original == f.base_long).all() and (f.track == f.track_long).all()
    results = []
    for m in [400, 800, 1200, 2000]:
        for name, g in [("both", df), ("combo", df[df.condition == "unseen_combo"]), *df.groupby("arm")]:
            results.append(score(g, name, m))
        if m == 1200:
            for (arm, seed), g in df.groupby(["arm", "seed"]):
                results.append(score(g, f"{arm}-{seed}", m))
    for arm, g in u.groupby("arm"):
        results.append(score(g, arm, 1200, False))
        for seed, z in g.groupby("seed"):
            results.append(score(z, f"{arm}-{seed}", 1200, False))
    csv(pd.DataFrame(results), "alarm")
    arms = ["original", "knees", "swing", "track", "knees_swing"]
    rows = []
    for m, t in f.groupby("ms"):
        for key in ["strict", "long", "full16"]:
            t["selected_" + key] = np.where(t.alert, t["track_" + key], t["base_" + key])
            t["delta_" + key] = t["track_" + key].astype(int) - t["base_" + key].astype(int)
        for name, z in [
            ("all", t),
            ("replica_gate_and_clean", t[t.gate & t.shared_clean]),
            *t.groupby("seed"),
        ]:
            g = z[z.entered]
            expected = 0.0
            variance = 0.0
            for _, block in g.groupby("block"):
                n = len(block)
                k = int(block.alert.sum())
                expected += k * block.delta_long.mean()
                if n > 1:
                    variance += k * (n - k) / (n - 1) * block.delta_long.var(ddof=0)
            alt = z[arms].copy()
            for a in arms:
                alt[a] = z[a] & (z[a + "_end16_deg"] < 20)
            rows.append(
                {
                    "ms": m,
                    "scope": name,
                    "n": len(z),
                    "entered": len(g),
                    "triggered": g.alert.sum(),
                    "base12": z.base_strict.sum(),
                    "selected12": z.selected_strict.sum(),
                    "track12": z.track_strict.sum(),
                    "base": z.base_long.sum(),
                    "copy": z.copy_long.sum(),
                    "selected": z.selected_long.sum(),
                    "track": z.track_long.sum(),
                    "fixed_survival16": z.track_full16.sum(),
                    "selected_ticks": z.loc[z.alert, "track_changed_ticks"].sum(),
                    "all_ticks": z.track_changed_ticks.sum(),
                    "benefit": (z.delta_long > 0).sum(),
                    "harm": (z.delta_long < 0).sum(),
                    "selected_benefit": (z.alert & (z.delta_long > 0)).sum(),
                    "selected_harm": (z.alert & (z.delta_long < 0)).sum(),
                    "same_count_random": z.base_long.sum() + expected,
                    "random_sd": np.sqrt(variance),
                    "global_random": z.base_long.sum() + g.alert.mean() * g.delta_long.sum(),
                    "oracle_onoff": z[["original", "track"]].max(axis=1).sum(),
                    "oracle_best_seed": z.groupby("seed")[arms].sum().max(axis=1).sum(),
                    "oracle_best_block": z.groupby("block")[arms].sum().max(axis=1).sum(),
                    "oracle_menu": z[arms].max(axis=1).sum(),
                    "under20_original": alt.original.sum(),
                    "under20_track": alt.track.sum(),
                    "under20_oracle": alt.max(axis=1).sum(),
                    "auc_fall": auc(-g.rear, g.base_fall12),
                    "auc_benefit": auc(-g.rear, g.delta_long > 0),
                }
            )
        saved = d["rigid"]["by_time"][f"A+{m}ms"]["all"]["arms"]
        for a in arms:
            assert t[a].sum() == saved[a]["strict12_alive16"]
    csv(pd.DataFrame(rows), "forks")
    tail = get("tail")
    tail["progress"] = tail.long & (tail.minimum_fraction >= 0.5)
    tail["progress_and_upright"] = tail.progress & (tail.end16 < 20)
    for a in arms:
        assert int(tail.loc[tail.arm == a, "long"].sum()) == int(f.loc[f.ms == 400, a].sum())
    g = tail.groupby(["arm", "seed"])[["long", "progress", "progress_and_upright"]].sum()
    csv(g.reset_index(), "extension")
    assert len(tail) == 6912
    csv(
        tail[tail.long]
        .groupby(["arm", "seed"])[["extension_m", "minimum_fraction", "end16", "post_work", "post_slip"]]
        .median()
        .reset_index(),
        "extension_conditional",
    )
    checks = {}
    for key in ["long", "progress", "progress_and_upright"]:
        z = tail[tail.arm != "replica"].pivot(
            index=["seed", "panel", "world"], columns="arm", values=key
        )
        checks[key] = {
            "fixed": z.sum().to_dict(),
            "gain": int((z.track & ~z.original).sum()),
            "loss": int((~z.track & z.original).sum()),
            "oracle": z.any(axis=1).sum(),
            "opt_per_seed": z.groupby(level=0).sum().max(axis=1).sum(),
            "opt_per_block": z.groupby(level=[0, 1]).sum().max(axis=1).sum(),
            "incremental_oracle_by_seed": (z.any(axis=1) & ~z.track).groupby(level=0).sum().to_dict(),
        }
    for k in ("post_work", "post_slip", "extension_m"):
        z = (
            tail[tail.long]
            .pivot(index=["seed", "panel", "world"], columns="arm", values=k)[["original", "track"]]
            .dropna()
        )
        checks[k] = {
            "both_long": len(z),
            "delta_median": (z.track - z.original).median(),
            "delta_mean": (z.track - z.original).mean(),
        }
    dump(checks, "extension_checks")


def other(d):
    evals = []
    for x in d["evaluations"].values():
        evals.append(
            dict(
                arm=x["arm"],
                seed=x["seed"],
                panel=x["panel"],
                matrix=x["matrix"],
                **{k: v for k, v in x["stops"].items() if isinstance(v, int)},
            )
        )
    assert len(evals) == 108 and len(d["curves"]) == 36
    csv(pd.DataFrame(evals).sort_values(["arm", "seed", "panel"]), "all_panels")
    pred = []
    for key, v in d["forecast"].items():
        z = v["test"]
        pred.append(
            dict(job=key, seed=v["seed"], arm=v["arm"], peak_mae_N=z["peak_mae_N"], **z["paired"])
        )
    csv(pd.DataFrame(pred), "forecast")
    nat = {k: v for k, v in d["timing"].items() if k not in ["raw", "issues", "scope"]}
    nat.update(
        candidate={
            k: d["candidate"][k]
            for k in (
                "registered",
                "observed",
                "system_denominator",
                "no_entry",
                "cross_validation",
                "rules",
            )
        },
        cards={
            k: {
                "risk": y["risk"],
                "contrasts": {a: b["vs_base"]["counts"] for a, b in y["arms"].items() if a != "base"},
            }
            for k, y in d["candidate"]["cards"].items()
        },
    )
    nat["contrast"] = {
        k: d["contrast"][k]
        for k in ["interpretation", "contrasts", "matched_complete", "completed_updates"]
    }
    dump(nat, "native")
    rigid = {}
    from collections import Counter

    assert len(d["dynamics"]) == 90
    for j, (name, x) in enumerate(d["rigid"]["by_time"].items()):
        group = [y for y in d["dynamics"].values() if y["block"] % 5 == j]
        assert len(group) == 18 and name == ["A+400ms", "A+800ms", "A+1200ms", "B+0ms", "B+100ms"][j]
        v = x["all"]
        context = {
            a: dict(sum((Counter(y["counts"][a]) for y in group), Counter()))
            for a in v["arms"]
            if a != "replica"
        }
        rigid[name] = {
            "blocks": v["blocks"],
            "gated_blocks": v["gated_blocks"],
            "comparable": v["comparable"],
            "disagreements": v["disagreements"],
            "arms": v["arms"],
            "dynamics": context,
        }
    dump(rigid, "rigid")


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    d, df, ctrl, tr, c, p = load(root)
    for k in ["seed", "condition", "panel", "turn"]:
        rows = df.groupby(["arm", k]).stage.value_counts().unstack(fill_value=0).reset_index()
        csv(rows, "by_" + k)
    csv(
        df.groupby(["arm", "seed", "condition", "panel", "turn"])[
            ["full", "fall", "exchange_joint", "dense_settled", "speed"]
        ]
        .sum()
        .reset_index(),
        "subgroups",
    )
    csv(ctrl.groupby(["seed", "arm", "panel"]).fall.sum().reset_index(), "controls")
    train = []
    for key, x in d["curves"].items():
        arm, seed = key.split("-")[-2:]
        y = pd.DataFrame(x["updates"])
        for start in range(0, 512, 64):
            g = y.iloc[start : start + 64]
            train.append(
                dict(
                    arm=arm,
                    seed=seed,
                    first=start + 1,
                    last=start + 64,
                    **g[["falls", "warn_any", "exchange_events", "stop", "locked_windows", "supported"]]
                    .sum()
                    .to_dict(),
                    **g[
                        [
                            "speed_mae",
                            "heading_mae",
                            "curvature_rad2",
                            "abs_lateral",
                            "grad_norm",
                            "actor_delta",
                        ]
                    ]
                    .mean()
                    .to_dict(),
                    signature=x["signature"],
                    actor_hash=x["actor_hash"],
                )
            )
        assert all(int(y[k].sum()) == v for k, v in x["totals"].items() if k in y)
    csv(pd.DataFrame(train), "learning")
    clips = []
    for seed, panel, w in [
        (8014, "now", 350),
        (8015, "now", 241),
        (8016, "now", 351),
        (8016, "straight", 351),
        (8012, "now", 123),
        (8013, "now", 123),
        (8014, "now", 363),
    ]:
        arr = df[(df.seed == seed) & (df.world == w) & (df.panel == panel)]
        assert len(arr) == 2
        clips.append(arr)
    csv(
        pd.concat(clips)[
            [
                "arm",
                "seed",
                "panel",
                "world",
                "stage",
                "stop",
                "restart",
                "first",
                "stop_peak",
                "stop_peak50",
                "stop_fast_n",
                "best",
                "tilt_entry",
                "tilt_release",
                "tilt_end",
                "tip_s",
                "loss_s",
                "reload_s",
                "post_switch_count",
                "sec1_rear",
                "sec2_rear",
                "sec3_rear",
                "sec1_peak20",
                "sec1_peak40",
                "full_J_m",
            ]
        ],
        "clips",
    )
    paired(c, p)
    shadow(root, d, df)
    other(d)
    print(
        f"Verified {len(train) * 64} actor updates, {len(d['evaluations'])} final panels, {len(df)} primary positions"
    )
