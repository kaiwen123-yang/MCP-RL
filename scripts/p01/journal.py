"""One-shot P01 ledger publication. Run from the frozen source with python -m p01.journal.

No local checkout, rebase, shared index, branch reset, log upload or user-disk
archive. A failed attempt leaves the local inputs and the remote ledger reusable.
"""
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BJ = dt.timezone(dt.timedelta(hours=8))
BOOK = "docs/S1_DAILY_WORKLOG.md"
REF = "refs/heads/main"
REPO = "kaiwen123-yang/MCP-RL"
RESULTS = ("value", "views", "boundary", "panel", "model", "aggregate", "gpu")
CASES = {"p01-v1-" + k: modes for k, modes in (
    ("m630801-s63091-A", (0, 1, 3)), ("m630801-s63092-A", (0, 1)),
    ("m630802-s63091-A", (0, 1, 3)), ("m630803-s63092-A", (0, 1, 3)))}
TASKS = {*RESULTS, "site", "gpu", *CASES, *("ship-" + k for k in CASES),
         *("bed-" + str(i) for i in range(3201, 3209))}
LABELS = dict(done="已完成", blocked="条件不满足", issue="已登记待核", error="执行异常",
              running="正在执行", pending="等待执行")
# Explicit positive list. Do not pass through free-form strings, logs or diagnostics.
FIELDS = set("""
gait moving_s duty_FL_FR_RL_RR_pct support_0_1_2_3_4_pct diagonal_within_two_pct intervals stride_median_s grf_peak_N loaded_center_speed_mm_s_p50_p95
repeats peak_allocated_MiB wall_s geometry_MAE_Ns geometry_history_MAE_Ns blocked_shuffle_p05_p50_p95_Ns shuffled_at_least_as_good
ok n cap old_tickets cases parent arms rows by_material parents material_mean material work_J loaded fresh
delta_loaded_J delta_fresh_J interaction_J switch switches two three cheapest_fixed fixed_J hindsight_J
rule_J gain_pct rule_gain_pct two_gain_pct two_fixed_J two_hindsight_J two_rule_gain_pct three_gain_pct
three_fixed_J three_hindsight_J three_rule_gain_pct old_quick old_protect timed stage schema
packings actual_steps contrasts x_m park_s mean_Ns normal_preload preload_forward_shear preload_reverse_shear
forward_minus_reverse_Ns forward_smaller mean_abs_shear_contrast_Ns mean_abs_preload_vs_fresh_Ns
leave_one_bed_out_ridge 1.0 10.0 100.0 surface history history_only shuffled per_bed by_site mae
summary all C0 C1 min_median_max actual_path_m apparent_progress_removed_m far_gate heading hz
legacy_heading legacy_motion_m legacy_pace legacy_score motion_m pace score peak_m new_minus_legacy
verified_files shared_parents window_s samples n_control removed_gt_actual_path removed_over_10mm
route_sign_reversals positive_return_pace tests static_end_s static_start_s legacy_scores new_scores
frozen_heading old_new_same_leg_checks source_sha256 sha256 new_physics_steps training_updates
observations post_release n_sources source_counts E-reward-development-B new_training_updates
threshold_um decisions argmin_counts gated_counts median_gain_um max_gain_um disagreements_vs_shared
quick protect wait detour common_8ms_n phase_counts bearing forecasts causal_linear common_mae_N
measured_future_decomposition_only shared private_per_foot reset age_only fixed_spectrum frozen_PANN
hold_last shared_worse_than_hold_last_n shared_private_distinct_n_at_1e_7_N
job source_commit status issued branches history mode accepted route_complete local_pass query_steps
physics_steps work_J expected matched_public observed paired eligible reference_90_J receipt_sha256
all_observed closed complete delta_90_minus_70_J rank_switch within_valid_actions_hindsight_pct valid_pairs_J
0 1 3 90_archive failed_or_absent launched_training
""".split())
NAMES = re.compile(r"(?:p2-ac-m63080[1-4]-s6309[12]-[AB](?:-A[01]C[01])?|m63080[1-4]|"
                   r"(?:rv3-value|p01-v1)-m63080[1-4]-s6309[12]-A)")
ENUMS = set("loaded fresh old_quick timed old_protect development w63-r3-frozen-receipt-v1 p01-boundary-v1 "
            "observed observed_with_negatives technical_or_fork_mismatch unmatched_acquisition unmatched_fork "
            "physical_result technical_interruption".split())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(x):
    return (json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def digest(h, n=64):
    return isinstance(h, str) and bool(re.fullmatch("[0-9a-f]{%d}" % n, h))


def public(v, field=""):
    if isinstance(v, dict):
        return {k: public(val, k) for k, val in v.items() if k in FIELDS or NAMES.fullmatch(k)}
    if isinstance(v, list):
        return [public(z, field) for z in v]
    if isinstance(v, str):
        if (field.endswith("sha256") and digest(v)) or (field == "source_commit" and digest(v, 40)):
            return v
        return v if v in ENUMS or NAMES.fullmatch(v) else None
    check(v is None or type(v) in (int, bool) or type(v) is float and math.isfinite(v), "invalid metric")
    return v


def timestamp(value):
    if not value:
        return None
    d = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    check(d.utcoffset() is not None, "timezone")
    return d.astimezone(BJ).isoformat(timespec="seconds")


def read(root, rel, expected=None):
    p = root / rel
    check(p.resolve(strict=True) == p and p.is_file() and p.stat().st_size <= 4_000_000, "unsafe input")
    raw = p.read_bytes()
    check(expected is None or sha(raw) == expected, "input digest")
    obj = json.loads(raw)
    check(isinstance(obj, dict), "JSON object")
    return obj, sha(raw)


def receipt(job, source, row, h):
    check(row["job"] == job and row["source_commit"] == source, "receipt identity")
    branches, seen = [], set()
    for branch in row["branches"]:
        label = (branch["history"], branch["mode"])
        check(label[0] in ("loaded", "fresh") and type(label[1]) is int and
              label[1] in CASES[job] and label not in seen, "branch identity")
        seen.add(label)
        v = {k: branch.get(k) for k in ("history", "mode", "accepted", "route_complete", "local_pass",
             "query_steps", "work_J", "exit_status", "result_sha256", "home_error_m", "slip_m", "peak_N",
             "reference_90_J", "matched_public", "metered", "sustained_reload", "commit_pass")}
        check(type(v["accepted"]) is bool and all(v[k] is None or type(v[k]) is bool
              for k in ("route_complete", "local_pass", "matched_public", "metered", "sustained_reload", "commit_pass")), "verdict")
        for k in ("query_steps", "work_J", "home_error_m", "slip_m", "peak_N", "reference_90_J"):
            check(v[k] is None or type(v[k]) in (float, int) and math.isfinite(v[k]), "measurement")
        check(v["result_sha256"] is None or digest(v["result_sha256"]), "branch hash")
        v["exit_status"] = public(v["exit_status"]) if isinstance(v["exit_status"], str) else None
        if isinstance(branch.get("gait"), dict):
            v["gait"] = public(branch["gait"])
        branches.append(v)
    steps = row["physics_steps"]
    check(type(row["issued"]) is int and row["issued"] == len(branches)
          and (steps is None or type(steps) is int and steps >= 0), "issue count")
    return dict(job=job, source_commit=source, receipt_sha256=h, issued=row["issued"], physics_steps=steps,
                status=row["status"] if row["status"] in ENUMS else "other", branches=branches)


def delivery(job, source, row, h, rec):
    url = "https://github.com/" + REPO + "/releases/tag/p01-dev-" + source[:12]
    check(row["ok"] is True and row["job"] == job and row["source_commit"] == source and
          row["receipt_sha256"] == rec["receipt_sha256"] and row["release"] == url, "delivery binding")
    check(type(row["bytes"]) is int and row["bytes"] >= 0, "release size")
    keys = {str(b["history"]) + "-" + str(b["mode"]) for b in rec["branches"]}
    media, missing = {}, row["missing"]
    for k, m in row["media"].items():
        check(k in keys and type(m["frames"]) is int and m["frames"] > 0 and digest(m["sha256"])
              and digest(m["pts_sha256"]), "media evidence")
        media[k] = {z: m[z] for z in ("frames", "sha256", "pts_sha256")}
    check(isinstance(missing, list) and set(missing) == keys - media.keys() and
          len(missing) == len(set(missing)), "unaccounted video")
    return dict(job=job, source_commit=source, receipt_sha256=rec["receipt_sha256"], delivery_sha256=h,
                ok=True, release=url, bytes=row["bytes"], media=media, missing=sorted(missing))


def metrics(name, x):
    if name == "boundary" and x.get("verified_files"):
        a = x["summary"]["all"]
        gap = a["min_median_max"]["apparent_progress_removed_m"][1]*1000
        return f"核验 {x['verified_files']} 条旧轨迹，目标切换多计的中位距离 {gap:.3f} mm，子分翻号 {a['route_sign_reversals']} 条。"
    if name == "value" and "material_mean" in x:
        return f"旧臂事后择优，材料等权双动作机会 {x['material_mean']['two_gain_pct']:.4f}%，仅供开发参考。"
    if name == "views" and "forecasts" in x:
        a = x["forecasts"]["causal_linear"]["common_mae_N"]
        return f"复核 {x['observations']} 个观测与 {x['common_8ms_n']} 个足样本，8 ms 共享预测 MAE {a['shared']:.3f} N，保持上一帧 {a['hold_last']:.3f} N。"
    if name == "gpu" and "repeats" in x:
        return f"GPU 复核 {x['repeats']} 组换标，几何误差 {x['geometry_MAE_Ns']:.5f} N·s，加入历史后 {x['geometry_history_MAE_Ns']:.5f} N·s。"
    if name == "aggregate" and "all_observed" in x:
        return f"四组开发父状态已汇总，完整观测 {sum(bool(v.get('complete')) for v in x['parents'])}/4。"
    if name == "model" and "packings" in x:
        return f"汇总 {x['packings']} 个独立颗粒床、{x['rows']} 行、{x['actual_steps']} 步，按床留一验证。"
    if name == "panel" and "cap" in x:
        return f"确认开发分支上限 {x['cap']}，未计作实际发出。"
    return ""


def collect(root):
    state, _ = read(root, "work/p01/d57/state.json")
    source = state["source"]
    check(digest(source, 40), "source")
    events = []
    for name, task in sorted(state["tasks"].items()):
        check(name in TASKS and task["state"] in LABELS, "task identity")
        att = timestamp(task.get("at"))
        h = task.get("sha256")
        check(h is None or digest(h), "task digest")
        event = dict(name=name, state=task["state"], at=att, sha256=h)
        if name in RESULTS and task["state"] == "done":
            x, raw_h = read(root, "work/p01/d57/out/" + name + ".json", h)
            event.update(sha256=raw_h, result=public(x))
        events.append(event)
    for job in CASES:
        p = "work/w63/jobs/" + job + "/receipt.json"
        q = "work/p01/delivery/" + job + ".remote.json"
        if not (root/p).is_file():
            check(not (root/q).is_file(), "missing local receipt")
            continue
        row, h = read(root, p)
        rec = receipt(job, source, row, h)
        events.append(dict(name=job, state="receipt", at=timestamp(row.get("finished")), sha256=h, result=rec))
        if (root/q).is_file():
            remote, rh = read(root, q)
            proof = delivery(job, source, remote, rh, rec)
            events.append(dict(name="ship-"+job, state="release", at=timestamp(remote.get("verified_at")),
                               sha256=rh, result=proof))
    return source, events


def describe(event, path):
    n, state, x = event["name"], event["state"], event.get("result", {})
    at = event.get("at")
    label = (at[11:19] + " " if at else "") + "`" + n + "`"
    if state == "release":
        text = (f"[GitHub Release]({x['release']}) 的交付回执已核对，{x['bytes']:,} B，"
                f"视频 {len(x['media'])} 段，合计 {sum(m['frames'] for m in x['media'].values())} 帧，"
                f"缺失 {len(x['missing'])} 段。")
    elif state == "receipt":
        counts = [sum(b[k] is True for b in x["branches"]) for k in ("route_complete", "local_pass", "accepted")]
        text = (f"本次发出 {x['issued']} 条分支，路线完成 {counts[0]}，局部通过 {counts[1]}，"
                f"联合通过 {counts[2]}。物理步数 {x['physics_steps'] if x['physics_steps'] is not None else '未核实'}。")
    else:
        text = LABELS[state] + "。" + metrics(n, x)
    ref = f" [结构化摘要](../{path})" if path else ""
    checkstr = (" 原件 SHA-256 `" + event["sha256"] + "`。") if event["sha256"] else ""
    lines = [f"- {label}　{text}{ref}{checkstr}"]
    if state == "receipt":
        mark = {True:"通过", False:"未通过", None:"未核实"}
        for b in x["branches"]:
            work = f"{b['work_J']:.4f} J" if b["work_J"] is not None else "无完整计量"
            steps = b["query_steps"] if b["query_steps"] is not None else "未核实"
            lines.append(f"  - {b['history']}，模式 {b['mode']}，查询步数 {steps}，路线{mark[b['route_complete']]}，"
                         f"局部{mark[b['local_pass']]}，联合{mark[b['accepted']]}，机械功 {work}。")
    return lines


def additions(source, events, book):
    prefix = "results/terrain_memory/p01/" + source[:12]
    days, files = {}, {}
    today = dt.datetime.now(BJ).date().isoformat()
    for event in events:
        # Notes, sampling time and mtime never enter event identity. Acknowledged
        # receipts are deduplicated even if delivery retries span midnight.
        key = sha(dump([source, event["name"], event["state"], event["sha256"]]))
        marker = "<!-- P01 " + key + " -->"
        if marker in book:
            continue
        day = (event.get("at") or today)[:10]
        path = None
        if "result" in event:
            path = prefix + "/" + event["name"] + "-" + key[:16] + ".json"
            files[path] = dump(dict(source=source, task=event["name"], kind=event["state"],
                                    input_sha256=event["sha256"], result=event["result"]))
        record = dict(event)
        record.pop("result", None)
        if path:
            record.update(path=path, published_sha256=sha(files[path]))
        days.setdefault(day, []).append((marker, record, describe(event, path)))
    if not days:
        return {}, 0
    lines = [book, ""]
    for day, rows in sorted(days.items()):
        rows.sort(key=lambda r: (r[1].get("at") or "", r[1]["name"], r[1]["state"]))
        index = dump(dict(date=day, timezone="Asia/Shanghai", source=source, events=[r[1] for r in rows]))
        index_path = prefix + "/events/" + day + "-" + sha(index)[:16] + ".json"
        files[index_path] = index
        lines.extend([f"## {day}　P01 开发增量记录", "",
                      f"北京时间，源码 `{source}`。[本批任务与校验值](../{index_path})。"
                      "各分支按原始回执计数，运行状态与发布状态分开记录。", ""])
        for marker, _, details in rows:
            lines.extend([marker, "", *details, ""])
    files[BOOK] = "\n".join(lines).encode()
    return files, sum(map(len, days.values()))


def git(root, env, *args, data=None):
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "-c", "push.followTags=false",
           "-c", "fetch.writeCommitGraph=false", "-c", "gc.auto=0", *args]
    proc = subprocess.run(cmd, cwd=root, env=env, input=data, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, stdin=subprocess.DEVNULL if data is None else None)
    if proc.returncode:
        # No git stderr, transport address, user note or subprocess environment in the report.
        raise RuntimeError("git-" + args[0])
    return proc.stdout


def origin(run):
    urls = []
    for extra in ((), ("--push",)):
        lines = run("remote", "get-url", *extra, "--all", "origin").decode().splitlines()
        check(len(lines) == 1, "origin count")
        path = lines[0].removesuffix("/").removesuffix(".git")
        check(path in {scheme + REPO for scheme in ("https://github.com/", "git@github.com:",
                      "ssh://git@github.com/", "ssh://git@github.com:22/", "ssh://git@ssh.github.com:443/")},
              "origin identity")
        urls.append(lines[0])
    return urls


def publish(root, source, events, idx):
    env = {k: v for k, v in os.environ.items() if k not in (
        "GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS")}
    env.update(GIT_INDEX_FILE=str(idx), GIT_TERMINAL_PROMPT="0", GIT_NO_REPLACE_OBJECTS="1",
               GIT_AUTHOR_NAME="P01 journal", GIT_COMMITTER_NAME="P01 journal",
               GIT_AUTHOR_EMAIL="p01-journal@users.noreply.github.com",
               GIT_COMMITTER_EMAIL="p01-journal@users.noreply.github.com")
    def run(*args, data=None):
        return git(root, env, *args, data=data)
    def rev(*args):
        h = run(*args).decode().strip()
        check(digest(h, 40), "git digest")
        return h
    fetch_url, push_url = origin(run)
    check(Path(run("rev-parse", "--show-toplevel").decode().strip()).resolve() == root, "worktree root")
    check(rev("rev-parse", "HEAD") == source, "worktree source")
    base = run("ls-remote", "--exit-code", fetch_url, REF).decode().strip().split()
    check(len(base) == 2 and base[1] == REF and digest(base[0], 40), "remote main")
    base = base[0]
    run("fetch", "--no-tags", "--no-recurse-submodules", "--no-write-fetch-head", "--refmap=", fetch_url, base)
    run("merge-base", "--is-ancestor", source, base)
    # read-tree and update-index only operate on a disposable private index.
    run("read-tree", base)
    entry = run("ls-tree", base, "--", BOOK)
    check(not entry or entry.startswith(b"100644 blob "), "ledger mode")
    book = run("cat-file", "blob", base + ":" + BOOK).decode() if entry else "# 每日工作日志\n"
    files, count = additions(source, events, book)
    if not count:
        return dict(ok=True, pushed=False, commit=base, events=0)
    for path, body in sorted(files.items()):
        if path != BOOK:
            check(not run("ls-tree", base, "--", path), "immutable report exists")
        blob = run("hash-object", "-w", "--stdin", data=body).decode().strip()
        check(digest(blob, 40), "blob hash")
        run("update-index", "--add", "--cacheinfo", "100644", blob, path)
    tree = rev("write-tree")
    changed = run("diff-tree", "--no-renames", "--name-only", "-r", base, tree).decode().splitlines()
    check(set(changed) == set(files), "unexpected tree changes")
    new = rev("commit-tree", tree, "-p", base, "-m", f"P01 Beijing journal +{count} ({source[:12]})")
    check(rev("rev-parse", new + "^") == base, "non fast-forward")
    # An ordinary atomic push declines a concurrent writer. The next invocation
    # reconstructs this append from the new main and deduplicates ambiguous retries.
    run("push", "--atomic", "--no-follow-tags", "--recurse-submodules=no",
        push_url, new + ":" + REF)
    return dict(ok=True, pushed=True, commit=new, events=count, files=len(files))


def execute(root):
    directory = root / "work/p01/d57"
    check(directory.resolve(strict=True) == directory, "work path")
    with (directory / "journal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source, events = collect(root)
        with tempfile.TemporaryDirectory(prefix="p01-index-") as tmp:
            return publish(root, source, events, Path(tmp)/"index")


if __name__ == "__main__":
    try:
        result = execute(ROOT)
    except Exception as exc:
        error = str(exc) if type(exc) is RuntimeError and str(exc).startswith("git-") else type(exc).__name__
        result = dict(ok=False, retry=True, error=error)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    raise SystemExit(0 if result["ok"] else 1)
