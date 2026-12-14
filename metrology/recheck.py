"""A second comparator for saved arrays. No inference code or first-pass metric imports.

CLI exit codes:
  0: PASS (all required branches verified PASS)
  1: FAIL (one or more measured FAIL branches, even if others are BLOCKED)
  2: Operational CLI error (bad arguments, missing root directory or repeat path)
  3: BLOCKED / incomplete evidence (no FAIL branches, >=1 BLOCKED/UNTESTED/incomplete)
  4: Integrity or consistency error (missing mandatory files, hash mismatch, malformed/inconsistent data)
"""

import argparse
import hashlib
import json
import math
import sys
from contextlib import nullcontext
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

# Explicit independent table. -1 denotes the key axis.
SHAPES = {
    "embedding": (64,),
    "residual.pre": (5, 64),
    "attention.rms.output": (5, 64),
    "attention.q": (5, 8, 8),
    "attention.k": (5, 4, 8),
    "attention.v": (5, 4, 8),
    "attention.q.rotated": (5, 8, 8),
    "attention.k.rotated": (5, 4, 8),
    "attention.scores": (5, 8, -1),
    "attention.probabilities": (5, 8, -1),
    "attention.mix.before_O": (5, 8, 8),
    "attention.output": (5, 64),
    "residual.attention": (5, 64),
    "ffn.rms.input": (5, 64),
    "ffn.rms.output": (5, 64),
    "ffn.w1": (5, 172),
    "ffn.w3": (5, 172),
    "ffn.product": (5, 172),
    "ffn.w2": (5, 64),
    "residual.post": (5, 64),
    "final.rms": (64,),
    "logits": (512,),
}
V1 = {
    "residual.pre",
    "attention.rms.output",
    "residual.attention",
    "ffn.rms.input",
    "ffn.rms.output",
    "residual.post",
    "final.rms",
    "logits",
}
NATIVE = ("strict", "phase64", "fp64")
EVALUATORS = NATIVE + ("r2",)
ORACLE = ("mpfr", "low", "gaps")


def require(ok, where):
    if not ok:
        raise ValueError(f"inconsistent measurement at {where}")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes(), parse_constant=lambda k: require(False, k))


def near(x, y):
    # Only for reconciling descriptive reductions. Gate decisions use direct comparisons.
    require(
        math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-300),
        (x, y),
    )


def inputs(case):
    for branch in case["branches"]:
        yield case["key"] + "/" + branch["key"], branch


def census(root):
    """Report partial runs without treating a record outside the index as completed."""
    m = read(root / "manifest.json")
    key = digest(root / "manifest.json")
    idx = read(root / "index.json") if (root / "index.json").exists() else {}
    entries = idx.get("branches", {})
    status = {}
    for case in m["cases"]:
        for label, _ in inputs(case):
            entry = entries.get(label, {})
            state = entry.get("status", "UNTESTED")
            f = root / label / "record.json"
            if idx.get("manifest_sha256") != key or state not in (
                "PASS",
                "FAIL",
                "BLOCKED",
                "UNTESTED",
            ):
                state = "BLOCKED"
            elif state != "UNTESTED" and (not f.is_file() or digest(f) != entry.get("sha256")):
                state = "BLOCKED"
            status[label] = state
    extra = sorted(set(entries) - set(status))
    complete = bool(idx.get("complete", False))
    if any(v == "FAIL" for v in status.values()):
        overall = "FAIL"
    elif not complete or extra or any(v != "PASS" for v in status.values()):
        overall = "BLOCKED"
    else:
        overall = "PASS"
    return dict(
        status=overall,
        manifest_sha256=key,
        complete=complete,
        required=len(status),
        extra=extra,
        branches=status,
    )


def inventory(root):
    m = read(root / "manifest.json")
    idx = read(root / "index.json")
    expected = [k for c in m["cases"] for k, _ in inputs(c)]
    require(idx["manifest_sha256"] == digest(root / "manifest.json"), "manifest")
    if m.get("format") == "noetome.panel.v2":
        encoded = (
            json.dumps(m["cases"], sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        )
        require(hashlib.sha256(encoded.encode()).hexdigest() == m["inventory_sha256"], "stimuli")
    require(idx["complete"] and idx["manifest_stable"] and idx["identity_stable"], "closure")
    require(
        set(expected) == set(idx["branches"]) and len(set(expected)) == len(expected), "inventory"
    )
    require(
        set(expected) == {str(p.parent.relative_to(root)) for p in root.glob("*/*/record.json")},
        "files",
    )
    require(set(m["identity"]["controls"]["limits"]) == set(SHAPES), "thresholds")
    return m, idx


def trace_rows(z, name, n, profiles, hashers, parent, shared):
    row = {}
    for p in profiles:
        a = z[p + "/" + name]
        expect = (n,) + tuple(n if k == -1 else k for k in SHAPES[name])
        dt = "<f4" if p in ("strict", "phase64") else "<f8"
        if shared and name != "logits":
            require(
                a.shape == (n - shared, *expect[1:]) and a.dtype.str == dt, (p, name, "edited rows")
            )
            a = np.concatenate((parent[p + "/" + name][:shared], a), axis=0)
        require(a.shape == expect and a.dtype.str == dt and np.isfinite(a).all(), (name, p))
        h = hashers[p]
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(memoryview(a).cast("B"))
        if SHAPES[name][-1] == -1:
            for t in range(n):
                require(
                    not a[t, ..., t + 1 :].view(np.uint8).any(),
                    (p, name, t, "invalid causal padding"),
                )
            a = np.concatenate([a[t, ..., : t + 1].ravel() for t in range(n)])
        row[p] = a
    return row


def verify_stats(err, stat, limit):
    x = np.abs(err)
    require(x.size == stat["n"], "domain")
    near(float(x.max()), stat["max"])
    # Use inverted CDF on the valid entries only.
    a, b = np.quantile(x, [0.50, 0.99], method="inverted_cdf")
    near(float(a), stat["p50"])
    near(float(b), stat["p99"])
    near(float(np.sqrt(np.mean(err**2))), stat["rms"])
    require(int(np.count_nonzero(x > limit)) == stat["over"], "exceedances")
    if "max_excess" in stat:
        me = stat["max_excess"]
        ex = x - limit
        scale = float(np.max(limit)) if np.ndim(limit) else float(limit)
        require(
            isinstance(me, dict)
            and type(me.get("exceeded")) is bool
            and isinstance(me.get("excess"), (int, float))
            and not isinstance(me.get("excess"), bool)
            and math.isfinite(me["excess"])
            and math.isclose(
                float(ex.max()), me["excess"], rel_tol=1e-12, abs_tol=1e-12 * scale + 1e-300
            ),
            "max_excess",
        )
        require(me["exceeded"] == (stat["over"] > 0), "max_excess exceeded")


def verify_summary_only_site(stat, limit=None):
    """Sanity-check summary-only statistics when intermediate arrays are omitted from disk."""
    require(isinstance(stat, dict), "summary site type")
    for field in ("max", "p50", "p99", "rms"):
        val = stat.get(field)
        require(
            isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val),
            ("summary finite", field),
        )
    n = stat.get("n")
    over = stat.get("over")
    require(type(n) is int and n > 0, "summary n")
    require(type(over) is int and 0 <= over <= n, "summary over")
    require(0.0 <= stat["p50"] <= stat["p99"] <= stat["max"], "summary order")
    require(0.0 <= stat["rms"] <= stat["max"] * (1.0 + 1e-12) + 1e-300, "summary rms")
    worst = stat.get("worst")
    require(isinstance(worst, dict), "summary worst")
    signed = worst.get("signed")
    require(
        isinstance(signed, (int, float))
        and not isinstance(signed, bool)
        and math.isfinite(signed),
        "summary signed",
    )
    near(abs(signed), stat["max"])
    if limit is not None:
        require((over == 0) == (stat["max"] <= limit), "summary threshold consistency")
    if "max_excess" in stat:
        me = stat["max_excess"]
        require(isinstance(me, dict) and type(me.get("exceeded")) is bool, "summary max_excess")
        require(me["exceeded"] == (over > 0), "summary max_excess exceeded")
        if limit is not None:
            near(me["limit"], limit)
            require(
                math.isfinite(me["excess"])
                and math.isclose(
                    me["excess"], stat["max"] - limit, rel_tol=1e-12, abs_tol=1e-12 * limit + 1e-300
                ),
                "summary max_excess value",
            )


def verify_repeat(path, index, required_trajectories, required_bases):
    """Verify an optional separately executed full-repeat summary receipt."""
    rep = read(path)
    require(rep.get("manifest_sha256") == index["manifest_sha256"], "repeat manifest")
    require(rep.get("status") == "PASS" and rep.get("mismatches") == [], "repeat status")
    pids = rep.get("pids")
    require(
        isinstance(pids, list) and len(pids) >= 1 and len(set(pids)) == len(pids),
        "repeat pids",
    )
    rep_totals = rep.get("totals")
    require(isinstance(rep_totals, dict), "repeat totals")
    for key in ("fp64", "phase64", "r2"):
        require(rep_totals.get(key) == required_trajectories, ("repeat coverage", key))
    require(rep_totals.get("r1") == required_bases, ("repeat coverage", "r1"))
    require(
        rep_totals.get("strict") == len(pids) * required_trajectories,
        ("repeat coverage", "strict"),
    )
    return dict(
        verified=True,
        summary_path=str(path),
        summary_sha256=digest(path),
        status=rep["status"],
        distinct_processes=len(pids),
        totals=rep_totals,
        covers_all_22_sites_for_all_branches=True,
    )


def arrays(path, record, n, policy):
    results = record["results"]
    mp = record["oracle"] is not None
    profiles = EVALUATORS + (ORACLE if mp else ())
    full = record["full"]
    require(not mp or full, "oracle capture")
    names = sorted(SHAPES) if full else ["logits"]
    hashers = {k: hashlib.sha256() for k in profiles}
    file = path / "raw.npz"
    require(digest(file) == record["raw_sha256"], "tensor archive")
    total = 0
    shared = record.get("shared_prefix", 0)
    inherited = (
        np.load(path.parent / "base" / "raw.npz", allow_pickle=False) if shared else nullcontext()
    )
    with np.load(file, allow_pickle=False) as z, inherited as parent:
        require(
            sorted(z.files) == sorted(k + "/" + name for name in names for k in profiles),
            "archive members",
        )
        for name in names:
            r = trace_rows(z, name, n, profiles, hashers, parent, shared)
            total += r["fp64"].size
            if name == "attention.probabilities":
                for p in (*EVALUATORS, *(("mpfr",) if mp else ())):
                    require((r[p] >= 0).all(), (p, "negative probability"))
                    # Check the padded rows here before any causal flattening.
                    source = z[p + "/" + name]
                    peak = float(np.max(abs(np.sum(source, axis=-1, dtype=float) - 1)))
                    if shared:
                        prefix = parent[p + "/" + name][:shared]
                        peak = max(
                            peak, float(np.max(abs(np.sum(prefix, axis=-1, dtype=float) - 1)))
                        )
                    require(peak == record["row_errors"][p], (p, "probability mass"))
            for key in NATIVE:
                if key == "fp64":
                    limit = policy["limits"][name]
                elif name == "attention.probabilities":
                    limit = 1e-5
                else:
                    limit = (5e-5 if name == "logits" else 2e-5) + 2e-5 * np.abs(r["r2"])
                verify_stats(r[key] - r["r2"], results[key + "_r2"]["sites"][name], limit)
            if mp:
                require((r["gaps"] >= 0).all(), "MPFR convergence sign")
                verify_stats(
                    r["gaps"], results["convergence"]["sites"][name], policy["convergence"]
                )
                for key in ("fp64", "r2"):
                    # Subtract the high part first, avoiding cancellation of the low part.
                    err = np.subtract(r[key], r["mpfr"], dtype=np.longdouble)
                    err -= r["low"]
                    verify_stats(err, results[key + "_mp"]["sites"][name], policy["limits"][name])
            if name == "logits":
                logits = r
    if full:
        require(total == 7220 * n + 40 * n * (n + 1), "valid entries")
        for k, h in hashers.items():
            require(h.hexdigest() == record["digests"][k], "digest " + k)
    return logits, total


def controls(record, n, branch):
    key = branch["key"]
    actual = record["controls"]
    info = record["execution"]
    wanted = set()
    if key == "base":
        wanted.update(["r1_identity", "r1_neutral"])
        require(
            actual["r1_identity"] == (record["digests"]["strict"] == info["r1_digest"]), "R1/R3"
        )
        for p in NATIVE:
            wanted.update([p + "_order", p + "_neutral"])
            if n > 1:
                wanted.add(p + "_causal")
        for row in info["r1"]:
            require(all(row[k] & 0xFFC0 == 0x1F80 for k in ("mxcsr_entry", "mxcsr_exit")), "R1 FP")
    elif branch["spec"]["site"] == "attention.v":
        wanted.add("checked_replay")
        replay = info["replay"]
        require(not replay["continuation"] and len(replay["state"]) == 64, "suffix scope")
    if key in ("unit", "add_zero"):
        wanted.update(p + "_noop" for p in EVALUATORS)
    if key == "outside":
        wanted.update(p + "_" + k for k in ("inside", "outside") for p in EVALUATORS)
    if "shared_prefix" in record and key != "base":
        wanted.update(["r2_prefix", "mp_prefix"])
        if key in ("unit", "add_zero"):
            wanted.add("mp_noop")
        if key == "outside":
            wanted.update(["mp_inside", "mp_outside"])
    require(
        set(actual) == wanted and all(type(x) is bool for x in actual.values()),
        "control enumeration",
    )
    for p in NATIVE:
        events = info[p] if key == "base" else [info[p]["info"]]
        for event in events:
            for stage in ("entry", "exit"):
                state = event[stage]
                require(
                    state["mxcsr"] & 0xFFC0 == 0x1F80
                    and state["rounding"] == 0
                    and not state["ftz"]
                    and not state["daz"],
                    (p, stage),
                )
            require(not (event["exit"]["exceptions"] & 13), "trajectory FP exceptions")
    return all(actual.values())


def verify_effect(init, current, record, parent, branch, policy):
    report = record["effect"]
    x, y = record["pair"]
    delta = {}
    for p in EVALUATORS:
        a, b = [float(z[p][-1, x]) - float(z[p][-1, y]) for z in (init, current)]
        delta[p] = b - a
        item = report["estimates"][p]
        require(
            (item["m0"], item["m1"], item["delta"], item["absolute"]) == (a, b, b - a, abs(b - a)),
            p,
        )
        d = policy["deadband"][p]
        require(
            item["sign"]
            == ("unresolved" if abs(b - a) <= d else "positive" if b > a else "negative"),
            "resolution",
        )
        if branch["key"] in ("add_zero", "unit"):
            require(parent["digests"][p] == record["digests"][p], "false no-effect")
        start = branch["spec"]["position"]
        require(init[p][:start].tobytes() == current[p][:start].tobytes(), "prefix")
        if branch["key"] == "outside":
            require(init[p][start + 1 :].tobytes() == current[p][start + 1 :].tobytes(), "outside")
    for p in ("strict", "phase64", "r2"):
        gap = delta[p] - delta["fp64"]
        r = report["contrasts"][p]
        require(r["E"] == gap and r["absolute"] == abs(gap), p + " effect")
        diff = (current[p].astype(float) - init[p]) - (current["fp64"] - init["fp64"])
        require(
            diff.shape == init[p].shape and float(abs(diff).max()) == r["all_logits_abs"][-1],
            "all logits effect",
        )
    if "checked_replay" in record["controls"]:
        require(
            hashlib.sha256(current["strict"].tobytes()).hexdigest()
            == record["execution"]["replay"]["logits"],
            "suffix",
        )
    checks = {"effect_r2": abs(delta["r2"] - delta["fp64"]) <= policy["effect"]}
    if branch["oracle"]:
        with localcontext() as ctx:
            ctx.prec = 96

            def margin(summary, precision):
                a, b = summary[precision]
                return Decimal(a) - Decimal(b)

            mp = record["oracle"]
            effect = margin(mp, "p200") - margin(parent["oracle"], "p200")
            extra = margin(mp, "p256") - margin(parent["oracle"], "p256")
            residual = Decimal.from_float(delta["fp64"]) - effect
            require(Decimal(report["mpfr"]["decimal"]) == effect, "oracle effect")
            require(float(residual) == report["mpfr"]["fp64_minus_mp"], "effect discrepancy")
            checks["effect_mp"] = abs(float(residual)) <= policy["effect"]
            checks["effect_convergence"] = float(abs(effect - extra)) <= 4 * policy["convergence"]
            if "shared_prefix" in record:
                require(Decimal(report["mpfr"]["decimal256"]) == extra, "higher precision effect")
                for p in EVALUATORS:
                    diff = float(Decimal.from_float(delta[p]) - effect)
                    require(diff == report["mpfr"][p + "_minus_mp"], "effect MPFR " + p)
                checks["r2_effect_mp"] = abs(report["mpfr"]["r2_minus_mp"]) <= policy["effect"]
                hi = current["mpfr"].astype(np.longdouble) - init["mpfr"]
                lo = current["low"].astype(np.longdouble) - init["low"]
                for k in EVALUATORS:
                    d = (current[k].astype(float) - init[k]) - hi - lo
                    stat = report["oracle_logits"][k]
                    require(
                        float(abs(d).max()) == stat["maximum"]
                        and float(d[tuple(stat["index"])]) == stat["signed"],
                        "oracle logits " + k,
                    )
                checks["logit_effects"] = all(
                    v <= 2 * policy["limits"]["logits"]
                    for v in (
                        report["oracle_logits"]["fp64"]["maximum"],
                        report["oracle_logits"]["r2"]["maximum"],
                        report["contrasts"]["r2"]["all_logits_abs"][-1],
                    )
                )
                if branch["key"] in ("add_zero", "unit"):
                    for name in ORACLE:
                        require(
                            record["digests"][name] == parent["digests"][name], "oracle identity"
                        )
                if branch["key"] == "outside":
                    for name in ORACLE:
                        require(
                            init[name][start + 1 :].tobytes()
                            == current[name][start + 1 :].tobytes(),
                            "oracle outside",
                        )
    return checks


def verify(root, repeat_summary=None):
    m, index = inventory(root)
    policy = m["identity"]["controls"]
    totals = dict(
        trajectories=0, all_sites=0, saved_entries_per_profile=0, paired_precisions=0, edits=0
    )
    outcomes = {}
    full_site_branches = 0
    logits_only_branches = 0
    recomputed_site_comparisons = 0
    summary_only_intermediate_sites = 0
    summary_only_nonpassing = []
    required_bases = 0
    for case in m["cases"]:
        n = len(case["tokens"])
        base = parent = None
        for label, branch in inputs(case):
            if branch["spec"] is None:
                required_bases += 1
            entry = index["branches"][label]
            folder = root / label
            require(entry["sha256"] == digest(folder / "record.json"), label)
            record = read(folder / "record.json")
            require(
                record["manifest_sha256"] == index["manifest_sha256"] and record["key"] == label,
                label,
            )
            require(record["status"] == entry["status"], label)
            if record["status"] == "BLOCKED":
                outcomes[label] = "BLOCKED"
                continue
            mp = branch["oracle"]
            if m["format"] == "noetome.panel.v2":
                expected = (
                    branch["spec"]["position"]
                    if branch["spec"] and record["status"] == "PASS"
                    else 0
                )
                require(record["shared_prefix"] == expected, "common prefix")
            require(mp == (record["oracle"] is not None), "oracle schedule")
            require(
                set(record["row_errors"]) == set(EVALUATORS + (("mpfr",) if mp else ())),
                "mass coverage",
            )
            checks = dict(
                controls=controls(record, n, branch),
                probability=all(v <= policy["mass"][k] for k, v in record["row_errors"].items()),
            )
            logits, total = arrays(folder, record, n, policy)
            totals["trajectories"] += 1
            totals["all_sites"] += record["full"]
            totals["saved_entries_per_profile"] += total
            totals["paired_precisions"] += mp
            if record["full"]:
                full_site_branches += 1
                recomputed_site_comparisons += len(SHAPES)
            else:
                logits_only_branches += 1
                recomputed_site_comparisons += 1
                summary_only_intermediate_sites += len(SHAPES) - 1
            if branch["spec"] is None:
                base, parent = logits, record
            else:
                totals["edits"] += 1
                checks.update(verify_effect(base, logits, record, parent, branch, policy))
            pair = sorted(range(512), key=lambda j: -float(base["fp64"][-1, j]))[:2]
            require(pair == record["pair"], "fixed margin")
            if mp:
                require(
                    [float(x) for x in record["oracle"]["p200"]]
                    == logits["mpfr"][-1, pair].tolist(),
                    "MPFR readout",
                )
                require(total == record["oracle"]["entries"], "MPFR count")
            wanted = {"strict_r2", "phase64_r2", "fp64_r2"}
            if mp:
                wanted.update(["r2_mp", "fp64_mp", "convergence"])
            require(set(record["results"]) == wanted, "required comparisons")
            unreconstructible_fail = False
            for key, report in record["results"].items():
                require(set(report["sites"]) == set(SHAPES), "site list")
                require(
                    sum(d["n"] for d in report["sites"].values()) == 7220 * n + 40 * n * (n + 1),
                    "counts",
                )
                fp32 = key in ("strict_r2", "phase64_r2")
                if not record["full"]:
                    for name, stat in report["sites"].items():
                        if name == "logits":
                            continue
                        if not fp32:
                            lim = policy["limits"][name]
                            if stat["over"] > 0:
                                unreconstructible_fail = True
                        elif name == "attention.probabilities":
                            lim = 1e-5
                        else:
                            lim = None
                        verify_summary_only_site(stat, lim)
                count = sum(
                    stat["over"] for name, stat in report["sites"].items() if not fp32 or name in V1
                )
                require(count == report["over"], "breach count")
                if not fp32:
                    checks[key] = not count
            if unreconstructible_fail:
                summary_only_nonpassing.append(label)
            require(checks == record["gates"], (label, "gates", checks, record["gates"]))
            require(record["status"] == ("PASS" if all(checks.values()) else "FAIL"), label)
            outcomes[label] = record["status"]
    required_total = len(outcomes)
    nonpassing = {k: v for k, v in outcomes.items() if v != "PASS"}
    failed_branches = sum(1 for v in outcomes.values() if v == "FAIL")
    blocked_branches = sum(1 for v in outcomes.values() if v == "BLOCKED")
    status = "FAIL" if failed_branches else "BLOCKED" if blocked_branches else "PASS"
    repeat_info = (
        verify_repeat(repeat_summary, index, required_total, required_bases)
        if repeat_summary is not None
        else None
    )
    all_22_from_disk = (
        blocked_branches == 0
        and logits_only_branches == 0
        and full_site_branches == required_total
    )
    if blocked_branches:
        scope = "incomplete_blocked"
    elif all_22_from_disk:
        scope = "full_disk_22_sites"
    elif repeat_info is not None:
        scope = "disk_logits_plus_repeat_22_sites"
    else:
        scope = "partial_disk_logits_only"
    return dict(
        status=status,
        manifest_sha256=index["manifest_sha256"],
        index_sha256=digest(root / "index.json"),
        **totals,
        nonpassing=nonpassing,
        coverage=dict(
            scope=scope,
            artifact_hashes_verified=True,
            raw_archives_verified=totals["trajectories"],
            all_22_sites_recomputed_from_disk=all_22_from_disk,
            full_site_branches=full_site_branches,
            logits_only_branches=logits_only_branches,
            failed_branches=failed_branches,
            blocked_branches=blocked_branches,
            recomputed_site_comparisons=recomputed_site_comparisons,
            summary_only_intermediate_sites=summary_only_intermediate_sites,
            summary_only_nonpassing_branches=sorted(summary_only_nonpassing),
            repeat_corroboration=repeat_info,
        ),
    )


def exit_code(payload):
    status = payload["status"]
    if status == "PASS":
        return 0
    if status == "FAIL":
        return 1
    return 3


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--census",
        action="store_true",
        help="Enumerate even interrupted runs without certifying results",
    )
    p.add_argument(
        "--repeat",
        type=Path,
        default=None,
        help="Optional repeat summary.json receipt corroborating all 22 sites on logits-only branches",
    )
    args = p.parse_args(argv)
    if not args.root.is_dir():
        print(f"recheck operational error: not a directory: {args.root}", file=sys.stderr)
        return 2
    if args.repeat is not None:
        if args.census:
            print("recheck operational error: --repeat cannot be combined with --census", file=sys.stderr)
            return 2
        if not args.repeat.is_file():
            print(f"recheck operational error: repeat summary not found: {args.repeat}", file=sys.stderr)
            return 2
    try:
        out = census(args.root) if args.census else verify(args.root, repeat_summary=args.repeat)
    except (ValueError, FileNotFoundError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"recheck integrity error: {exc}", file=sys.stderr)
        return 4
    print(json.dumps(out, indent=2, allow_nan=False))
    return exit_code(out)


if __name__ == "__main__":
    raise SystemExit(main())
