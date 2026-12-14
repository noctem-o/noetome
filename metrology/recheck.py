"""A second comparator for saved arrays. No inference code or first-pass metric imports.

CLI exit codes:
  0: Successful verification within the declared mode and coverage scope
  1: Measured numerical failure (one or more FAIL branches, even if others are BLOCKED/UNTESTED)
  2: Operational or unexpected internal verifier error
  3: BLOCKED or incomplete required evidence (no FAIL branches, >=1 BLOCKED/UNTESTED/incomplete)
  4: Artifact integrity or consistency failure (missing completed files, hash mismatch, malformed/inconsistent data)
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import struct
import sys
import traceback
import zipfile
import zlib
from contextlib import nullcontext
from decimal import Decimal, InvalidOperation, localcontext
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
REPEAT_PROFILES = frozenset(("fp64", "phase64", "r2", "r1", "strict"))
REPEAT_SUMMARY_KEYS = frozenset(("manifest_sha256", "status", "mismatches", "pids", "totals"))
REPEAT_PROCESSES = 10
ARCHIVE_DECODE_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    EOFError,
    zlib.error,
    struct.error,
)
INTEGRITY_ERRORS = (
    ValueError,
    FileNotFoundError,
    KeyError,
    IndexError,
    OSError,
    json.JSONDecodeError,
    InvalidOperation,
    *ARCHIVE_DECODE_ERRORS,
)


def require(ok, where):
    if not ok:
        raise ValueError(f"inconsistent measurement at {where}")


def is_num(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_int(val):
    return type(val) is int


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    try:
        return json.loads(path.read_bytes(), parse_constant=lambda k: require(False, k))
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError(f"malformed JSON at {path}: {type(exc).__name__}: {exc}") from exc


def near(x, y):
    # Only for reconciling descriptive reductions. Gate decisions use direct comparisons.
    require(
        is_num(x) and is_num(y) and math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-300),
        (x, y),
    )


def expected_shape(name, n):
    return (n,) + tuple(n if k == -1 else k for k in SHAPES[name])


def expected_count(name, n):
    if SHAPES[name][-1] == -1:
        # Causal lower triangle (k <= t): n*(n+1)//2 pairs * 5 layers * 8 heads.
        return 20 * n * (n + 1)
    return math.prod(expected_shape(name, n))


def infer_tokens(site, size):
    require(site in SHAPES and is_int(size) and size > 0, ("site size", site, size))
    if SHAPES[site][-1] == -1:
        require(size % 20 == 0, ("causal size", site, size))
        q = size // 20
        root = math.isqrt(1 + 4 * q)
        require(root * root == 1 + 4 * q and (root - 1) % 2 == 0, ("causal tokens", site, size))
        n = (root - 1) // 2
        require(n > 0 and expected_count(site, n) == size, ("causal tokens", site, size))
        return n
    per_pos = math.prod(SHAPES[site])
    require(size % per_pos == 0, ("site tokens", site, size))
    return size // per_pos


def unflatten_index(flat_idx, site, n):
    """Map a C-order flattened valid entry index back to its tensor coordinate."""
    require(is_int(flat_idx) and 0 <= flat_idx < expected_count(site, n), ("flat index", site))
    if SHAPES[site][-1] == -1:
        q = flat_idx // 20
        t = (math.isqrt(1 + 4 * q) - 1) // 2
        while 20 * (t + 1) * (t + 2) <= flat_idx:
            t += 1
        while 20 * t * (t + 1) > flat_idx:
            t -= 1
        rem = flat_idx - 20 * t * (t + 1)
        layer, head, k = np.unravel_index(rem, (5, 8, t + 1))
        return [int(t), int(layer), int(head), int(k)]
    return list(map(int, np.unravel_index(flat_idx, expected_shape(site, n))))


def valid_index(idx, site, n):
    shape = expected_shape(site, n)
    if not isinstance(idx, list) or len(idx) != len(shape):
        return False
    if not all(is_int(c) and 0 <= c < dim for c, dim in zip(idx, shape, strict=True)):
        return False
    if SHAPES[site][-1] == -1 and idx[-1] > idx[0]:
        return False
    return True


def inputs(case):
    require(isinstance(case, dict) and isinstance(case.get("key"), str), "case")
    branches = case.get("branches")
    require(isinstance(branches, list), ("case branches", case["key"]))
    for branch in branches:
        require(isinstance(branch, dict) and isinstance(branch.get("key"), str), "branch")
        yield case["key"] + "/" + branch["key"], branch


def validate_manifest(m, *, check_duplicates=True):
    require(isinstance(m, dict), "manifest type")
    cases = m.get("cases")
    require(isinstance(cases, list), "manifest cases")
    expected = [k for c in cases for k, _ in inputs(c)]
    if check_duplicates:
        require(len(set(expected)) == len(expected), "inventory")
    if m.get("format") == "noetome.panel.v2":
        encoded = (
            json.dumps(m["cases"], sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        )
        require(hashlib.sha256(encoded.encode()).hexdigest() == m.get("inventory_sha256"), "stimuli")
    ident = m.get("identity")
    require(isinstance(ident, dict), "identity")
    ctrls = ident.get("controls")
    require(isinstance(ctrls, dict), "controls")
    limits = ctrls.get("limits")
    require(isinstance(limits, dict) and set(limits) == set(SHAPES), "thresholds")
    return expected


def census(root):
    """Inventory-only run enumeration without numerical array verification."""
    m = read(root / "manifest.json")
    expected = validate_manifest(m)
    key = digest(root / "manifest.json")
    idx_path = root / "index.json"
    if idx_path.exists():
        idx = read(idx_path)
        require(isinstance(idx, dict), "index type")
        if "complete" in idx:
            require(type(idx["complete"]) is bool, "closure")
        if "branches" in idx:
            require(isinstance(idx["branches"], dict), "index branches")
    else:
        idx = {}
    entries = idx.get("branches", {})
    status = {}
    for label in expected:
        entry = entries.get(label, {})
        require(isinstance(entry, dict), ("index entry", label))
        state = entry.get("status", "UNTESTED")
        f = root / label / "record.json"
        if idx.get("manifest_sha256") != key or state not in (
            "PASS",
            "FAIL",
            "BLOCKED",
            "UNTESTED",
        ):
            state = "BLOCKED"
        elif state != "UNTESTED":
            if not f.is_file() or digest(f) != entry.get("sha256"):
                state = "BLOCKED"
            else:
                rec = read(f)
                require(isinstance(rec, dict), ("record type", label))
                require(
                    rec.get("manifest_sha256") == key
                    and rec.get("key") == label
                    and rec.get("status") == state,
                    label,
                )
                if state in ("PASS", "FAIL") and not f.with_name("raw.npz").is_file():
                    state = "BLOCKED"
        status[label] = state
    extra = sorted(set(entries) - set(status))
    complete = idx.get("complete", False)
    if any(v == "FAIL" for v in status.values()):
        overall = "FAIL"
    elif not complete or extra or any(v != "PASS" for v in status.values()):
        overall = "BLOCKED"
    else:
        overall = "PASS"
    counts = Counter(status.values())
    return dict(
        mode="census",
        status=overall,
        manifest_sha256=key,
        complete=complete,
        required=len(status),
        extra=extra,
        branches=status,
        coverage=dict(
            mode="census",
            scope="inventory_only_non_numerical",
            assurance_level="recorded_inventory_only",
            numerical_arrays_verified=False,
            complete=complete,
            branch_status_counts=dict(sorted(counts.items())),
            extra_branches=len(extra),
        ),
    )


def inventory(root, *, allow_incomplete=False):
    m = read(root / "manifest.json")
    expected = validate_manifest(m, check_duplicates=False)
    idx = read(root / "index.json")
    require(isinstance(idx, dict), "index type")
    require(idx.get("manifest_sha256") == digest(root / "manifest.json"), "manifest")
    complete = idx.get("complete")
    require(type(complete) is bool, "closure")
    branches = idx.get("branches")
    require(isinstance(branches, dict), "index branches")
    for label, entry in branches.items():
        require(isinstance(label, str) and isinstance(entry, dict), ("index entry", label))
    require(set(expected) == set(branches) and len(set(expected)) == len(expected), "inventory")
    on_disk = {str(p.parent.relative_to(root)) for p in root.glob("*/*/record.json")}
    if complete:
        require(
            idx.get("manifest_stable") is True and idx.get("identity_stable") is True, "closure"
        )
        require(set(expected) == on_disk, "files")
    else:
        require(allow_incomplete, "closure")
        if "manifest_stable" in idx:
            require(idx["manifest_stable"] is True, "closure")
        if "identity_stable" in idx:
            require(idx["identity_stable"] is True, "closure")
        completed = set()
        for label in expected:
            state = branches[label].get("status")
            require(state in ("PASS", "FAIL", "BLOCKED", "UNTESTED"), ("branch status", label))
            if state != "UNTESTED":
                completed.add(label)
        require(on_disk == completed, "files")
    return m, idx


def trace_rows(z, name, n, profiles, hashers, parent, shared):
    row = {}
    for p in profiles:
        a = z[p + "/" + name]
        expect = expected_shape(name, n)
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


def verify_stats(
    err,
    stat,
    limit,
    *,
    site=None,
    n_tokens=None,
    candidate=None,
    reference=None,
    reference_low=None,
):
    require(isinstance(stat, dict), "stat type")
    x = np.abs(err)
    require(is_int(stat.get("n")) and x.size == stat["n"], "domain")
    near(float(x.max()), stat["max"])
    # Use inverted CDF on the valid entries only.
    a, b = np.quantile(x, [0.50, 0.99], method="inverted_cdf")
    near(float(a), stat["p50"])
    near(float(b), stat["p99"])
    near(float(np.sqrt(np.mean(err**2))), stat["rms"])
    require(is_int(stat.get("over")) and int(np.count_nonzero(x > limit)) == stat["over"], "exceedances")
    if "max_excess" in stat:
        me = stat["max_excess"]
        require(isinstance(me, dict), "max_excess")
        expected_site = site
        if expected_site is None and isinstance(stat.get("worst"), dict):
            ws = stat["worst"].get("site")
            if isinstance(ws, str):
                expected_site = ws
        me_site = me.get("site")
        require(isinstance(me_site, str) and me_site in SHAPES, "max_excess site")
        if expected_site is not None:
            require(me_site == expected_site, "max_excess site")
        tok = n_tokens if n_tokens is not None else infer_tokens(me_site, x.size)
        require(expected_count(me_site, tok) == x.size, "max_excess domain")

        if candidate is not None and reference is not None:
            tie_err = np.subtract(candidate, reference, dtype=np.float64)
            if reference_low is not None:
                tie_err = tie_err - reference_low
        else:
            tie_err = err.astype(np.float64)

        ex_f64 = np.abs(tie_err) - limit
        ex_arg = int(np.argmax(ex_f64))
        ex = x - limit
        scale = float(np.max(limit)) if np.ndim(limit) else float(limit)

        expected_idx = unflatten_index(ex_arg, me_site, tok)
        idx = me.get("index")
        require(
            isinstance(idx, list) and all(is_int(c) for c in idx) and idx == expected_idx,
            "max_excess index",
        )

        expected_lim = float(limit.flat[ex_arg]) if np.ndim(limit) else float(limit)
        require(is_num(me.get("limit")), "max_excess limit")
        near(me["limit"], expected_lim)

        expected_signed_f64 = float(tie_err.flat[ex_arg])
        require(is_num(me.get("signed")), "max_excess signed")
        near(me["signed"], expected_signed_f64)
        require(
            math.isclose(
                float(err.flat[ex_arg]),
                me["signed"],
                rel_tol=1e-12,
                abs_tol=1e-12 * max(scale, abs(expected_signed_f64)) + 1e-300,
            ),
            "max_excess signed longdouble",
        )

        require(is_num(me.get("excess")), "max_excess excess")
        require(
            math.isclose(
                float(ex_f64.flat[ex_arg]),
                me["excess"],
                rel_tol=1e-12,
                abs_tol=1e-12 * scale + 1e-300,
            )
            and math.isclose(
                float(ex.max()),
                me["excess"],
                rel_tol=1e-12,
                abs_tol=1e-12 * scale + 1e-300,
            ),
            "max_excess",
        )
        require(
            type(me.get("exceeded")) is bool and me["exceeded"] == (stat["over"] > 0),
            "max_excess exceeded",
        )
        if candidate is not None and reference is not None:
            expected_low = 0.0 if reference_low is None else float(reference_low.flat[ex_arg])
            require(
                is_num(me.get("candidate")) and me["candidate"] == float(candidate.flat[ex_arg]),
                "max_excess candidate",
            )
            require(
                is_num(me.get("reference")) and me["reference"] == float(reference.flat[ex_arg]),
                "max_excess reference",
            )
            require(
                is_num(me.get("reference_low")) and me["reference_low"] == expected_low,
                "max_excess reference_low",
            )
        elif "candidate" in me or "reference" in me or "reference_low" in me:
            require(is_num(me.get("candidate")) and is_num(me.get("reference")), "max_excess operands")
            ref_low = me.get("reference_low", 0.0)
            require(is_num(ref_low), "max_excess reference_low")
            op_scale = max(abs(me["candidate"]), abs(me["reference"]), scale, 1.0)
            require(
                math.isclose(
                    me["signed"],
                    (me["candidate"] - me["reference"]) - ref_low,
                    rel_tol=1e-12,
                    abs_tol=1e-12 * op_scale + 1e-300,
                ),
                "max_excess operand consistency",
            )


def verify_summary_only_site(stat, name, n_tokens, *, limit=None, affine=None):
    """Sanity-check summary-only statistics when intermediate arrays are omitted from disk.

    This establishes internal algebraic and domain consistency only; it cannot independently
    reconstruct omitted intermediate tensors.
    """
    require(isinstance(stat, dict), ("summary site type", name))
    for field in ("max", "p50", "p99", "rms"):
        require(is_num(stat.get(field)), ("summary finite", name, field))
    n = stat.get("n")
    over = stat.get("over")
    require(is_int(n) and n == expected_count(name, n_tokens), ("summary n", name))
    require(is_int(over) and 0 <= over <= n, ("summary over", name))
    require(0.0 <= stat["p50"] <= stat["p99"] <= stat["max"], ("summary order", name))
    min_rms = stat["max"] / math.sqrt(n)
    require(
        min_rms * (1.0 - 1e-12) - 1e-300
        <= stat["rms"]
        <= stat["max"] * (1.0 + 1e-12) + 1e-300,
        ("summary rms", name),
    )
    worst = stat.get("worst")
    require(isinstance(worst, dict), ("summary worst", name))
    signed = worst.get("signed")
    require(is_num(signed), ("summary signed", name))
    near(abs(signed), stat["max"])
    if "site" in worst:
        require(worst["site"] == name, ("summary worst site", name))
    if "index" in worst:
        require(valid_index(worst["index"], name, n_tokens), ("summary worst index", name))
    if "candidate" in worst or "reference" in worst:
        require(
            is_num(worst.get("candidate")) and is_num(worst.get("reference")),
            ("summary worst operands", name),
        )
        ref_low = worst.get("reference_low", 0.0)
        require(is_num(ref_low), ("summary worst reference_low", name))
        op_scale = max(abs(worst["candidate"]), abs(worst["reference"]), stat["max"], 1.0)
        require(
            math.isclose(
                signed,
                (worst["candidate"] - worst["reference"]) - ref_low,
                rel_tol=1e-12,
                abs_tol=1e-12 * op_scale + 1e-300,
            ),
            ("summary worst consistency", name),
        )
    if limit is not None:
        require((over == 0) == (stat["max"] <= limit), ("summary threshold consistency", name))
        if over == n:
            require(stat["p50"] > limit, ("summary all-over p50", name))
    if affine is not None:
        base_tol, rel_tol = affine
        # For L(y) = base_tol + rel_tol * |y| >= base_tol, any exceedance requires max > base_tol.
        if over > 0:
            require(stat["max"] > base_tol, ("summary affine minimum bound", name))
        if "reference" in worst:
            worst_lim = base_tol + rel_tol * abs(worst["reference"])
            if abs(signed) > worst_lim:
                require(over >= 1, ("summary affine worst witness", name))
    if "max_excess" in stat:
        me = stat["max_excess"]
        require(isinstance(me, dict) and type(me.get("exceeded")) is bool, ("summary max_excess", name))
        require(me["exceeded"] == (over > 0), ("summary max_excess exceeded", name))
        if "site" in me:
            require(me["site"] == name, ("summary max_excess site", name))
        if "index" in me:
            require(valid_index(me["index"], name, n_tokens), ("summary max_excess index", name))
        if "limit" in me:
            require(is_num(me["limit"]) and me["limit"] >= 0.0, ("summary max_excess limit", name))
        if "excess" in me:
            require(is_num(me["excess"]), ("summary max_excess value", name))
            require((me["excess"] > 0.0) == me["exceeded"], ("summary max_excess sign", name))
        if "signed" in me:
            require(is_num(me["signed"]), ("summary max_excess signed", name))
            require(
                abs(me["signed"]) <= stat["max"] * (1.0 + 1e-12) + 1e-300,
                ("summary max_excess bound", name),
            )
            if "limit" in me and "excess" in me:
                sc = max(me["limit"], stat["max"])
                require(
                    math.isclose(
                        me["excess"],
                        abs(me["signed"]) - me["limit"],
                        rel_tol=1e-12,
                        abs_tol=1e-12 * sc + 1e-300,
                    ),
                    ("summary max_excess identity", name),
                )
        if limit is not None:
            near(me["limit"], limit)
            require(
                math.isclose(
                    me["excess"], stat["max"] - limit, rel_tol=1e-12, abs_tol=1e-12 * limit + 1e-300
                ),
                ("summary max_excess value", name),
            )
        elif affine is not None:
            base_tol, rel_tol = affine
            if "limit" in me:
                require(
                    me["limit"] >= base_tol * (1.0 - 1e-12),
                    ("summary max_excess affine floor", name),
                )
                if "reference" in me:
                    require(is_num(me["reference"]), ("summary max_excess reference", name))
                    near(me["limit"], base_tol + rel_tol * abs(me["reference"]))
            if "excess" in me:
                sc = max(stat["max"], base_tol)
                require(
                    me["excess"] <= stat["max"] - base_tol + 1e-12 * sc + 1e-300,
                    ("summary max_excess affine ceiling", name),
                )


def verify_repeat(path, manifest, index, required_trajectories, base_labels, record_digests):
    """Verify repeat summary metadata and, when present, reconcile all 10 per-process receipts."""
    rep = read(path)
    require(isinstance(rep, dict), "repeat summary type")
    require(set(rep) == REPEAT_SUMMARY_KEYS, "repeat summary schema")
    require(rep["manifest_sha256"] == index["manifest_sha256"], "repeat manifest")
    require(
        rep["status"] == "PASS"
        and isinstance(rep["mismatches"], list)
        and len(rep["mismatches"]) == 0,
        "repeat status",
    )
    pids = rep["pids"]
    require(
        isinstance(pids, list)
        and len(pids) == REPEAT_PROCESSES
        and all(is_int(pid) and pid > 0 for pid in pids)
        and len(set(pids)) == REPEAT_PROCESSES,
        "repeat pids",
    )
    rep_totals = rep["totals"]
    require(
        isinstance(rep_totals, dict)
        and set(rep_totals) == REPEAT_PROFILES
        and all(is_int(v) for v in rep_totals.values()),
        "repeat totals",
    )
    required_bases = len(base_labels)
    for key in ("fp64", "phase64", "r2"):
        require(rep_totals[key] == required_trajectories, ("repeat coverage", key))
    require(rep_totals["r1"] == required_bases, ("repeat coverage", "r1"))
    require(
        rep_totals["strict"] == REPEAT_PROCESSES * required_trajectories,
        ("repeat coverage", "strict"),
    )

    # Check whether sibling per-process receipts (00.json..09.json) exist alongside summary.json.
    receipt_paths = [path.parent / f"{i:02d}.json" for i in range(REPEAT_PROCESSES)]
    present = [p.is_file() for p in receipt_paths]
    if any(present):
        require(all(present), "repeat missing process receipts")
        strict_bin = (
            manifest.get("identity", {}).get("build", {}).get("strict", {}).get("sha256")
        )
        reconciled_counts = Counter()
        receipt_hashes = {}
        expected_labels = set(record_digests)
        for i, rpath in enumerate(receipt_paths):
            rc = read(rpath)
            require(isinstance(rc, dict), ("repeat receipt type", rpath.name))
            require(rc.get("manifest_sha256") == index["manifest_sha256"], ("repeat receipt manifest", rpath.name))
            require(rc.get("all_paths") is (i == 0), ("repeat receipt all_paths", rpath.name))
            require(is_int(rc.get("pid")) and rc["pid"] == pids[i], ("repeat receipt pid", rpath.name))
            if strict_bin is not None:
                require(rc.get("binary") == strict_bin, ("repeat receipt binary", rpath.name))
            rows = rc.get("rows")
            require(isinstance(rows, dict) and set(rows) == expected_labels, ("repeat receipt rows", rpath.name))
            for label, item in rows.items():
                require(isinstance(item, dict), ("repeat row", rpath.name, label))
                require(
                    isinstance(item.get("mismatch"), list) and len(item["mismatch"]) == 0,
                    ("repeat mismatch", rpath.name, label),
                )
                wanted = {"strict"}
                if i == 0:
                    wanted.update(("fp64", "phase64", "r2"))
                    if label in base_labels:
                        wanted.add("r1")
                digests = item.get("digests")
                require(
                    isinstance(digests, dict) and set(digests) == wanted,
                    ("repeat row profiles", rpath.name, label),
                )
                for prof, val in digests.items():
                    target_prof = "strict" if prof == "r1" else prof
                    require(
                        isinstance(val, str) and val == record_digests[label][target_prof],
                        ("repeat digest", rpath.name, label, prof),
                    )
                    reconciled_counts[prof] += 1
            receipt_hashes[rpath.name] = digest(rpath)
        require(dict(reconciled_counts) == rep_totals, "repeat totals reconcile")
        return dict(
            assurance_level="independently_reconciled_repeat_receipts",
            verified=True,
            summary_integrity_verified=True,
            per_process_receipts_reconciled=True,
            sample_00_full_22_site_digests_reconciled=True,
            all_22_sites_independently_reproduced=False,
            covers_all_22_sites_for_all_branches=False,
            summary_path=str(path),
            summary_sha256=digest(path),
            process_receipt_hashes=receipt_hashes,
            status=rep["status"],
            distinct_processes=len(pids),
            totals=rep_totals,
            reconciled_process_receipts=REPEAT_PROCESSES,
            reconciled_digests=dict(sorted(reconciled_counts.items())),
            note=(
                "Reconciled 10 distinct retained process receipts (00.json..09.json) and all "
                "per-branch 22-site numerical digests against checked branch records. This is "
                "retained-receipt reconciliation, not fresh re-execution by recheck."
            ),
        )

    return dict(
        assurance_level="recorded_aggregate_summary",
        verified=False,
        summary_integrity_verified=True,
        per_process_receipts_reconciled=False,
        sample_00_full_22_site_digests_reconciled=False,
        all_22_sites_independently_reproduced=False,
        covers_all_22_sites_for_all_branches=False,
        summary_path=str(path),
        summary_sha256=digest(path),
        status=rep["status"],
        distinct_processes=len(pids),
        totals=rep_totals,
        reconciled_process_receipts=0,
        reconciled_digests={},
        unverified_basis=(
            "Aggregate summary.json passed schema, manifest, ten-PID, and inventory-total checks "
            "only; per-process receipts (00.json..09.json) and individual branch digests were not "
            "present, so full 22-site corroboration is NOT established."
        ),
    )


def arrays(path, record, n, policy):
    results = record["results"]
    mp = record["oracle"] is not None
    profiles = EVALUATORS + (ORACLE if mp else ())
    full = record["full"]
    require(type(full) is bool, "full flag")
    require(not mp or full, "oracle capture")
    names = sorted(SHAPES) if full else ["logits"]
    hashers = {k: hashlib.sha256() for k in profiles}
    file = path / "raw.npz"
    require(digest(file) == record["raw_sha256"], "tensor archive")
    total = 0
    shared = record.get("shared_prefix", 0)
    try:
        inherited = (
            np.load(path.parent / "base" / "raw.npz", allow_pickle=False)
            if shared
            else nullcontext()
        )
        with np.load(file, allow_pickle=False) as z, inherited as parent:
            require(hasattr(z, "files"), "tensor archive format")
            if shared:
                require(hasattr(parent, "files"), "parent tensor archive format")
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
                    verify_stats(
                        r[key] - r["r2"],
                        results[key + "_r2"]["sites"][name],
                        limit,
                        site=name,
                        n_tokens=n,
                        candidate=r[key],
                        reference=r["r2"],
                    )
                if mp:
                    require((r["gaps"] >= 0).all(), "MPFR convergence sign")
                    verify_stats(
                        r["gaps"],
                        results["convergence"]["sites"][name],
                        policy["convergence"],
                        site=name,
                        n_tokens=n,
                    )
                    for key in ("fp64", "r2"):
                        # Subtract the high part first, avoiding cancellation of the low part.
                        err = np.subtract(r[key], r["mpfr"], dtype=np.longdouble)
                        err -= r["low"]
                        verify_stats(
                            err,
                            results[key + "_mp"]["sites"][name],
                            policy["limits"][name],
                            site=name,
                            n_tokens=n,
                            candidate=r[key],
                            reference=r["mpfr"],
                            reference_low=r["low"],
                        )
                if name == "logits":
                    logits = r
    except ARCHIVE_DECODE_ERRORS as exc:
        raise ValueError(f"malformed tensor archive at {file}: {type(exc).__name__}: {exc}") from exc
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
    m, index = inventory(root, allow_incomplete=True)
    complete = index["complete"]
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
    base_labels = set()
    record_digests = {}
    for case in m["cases"]:
        n = len(case["tokens"])
        base = parent = None
        for label, branch in inputs(case):
            if branch["spec"] is None:
                base_labels.add(label)
            entry = index["branches"][label]
            entry_status = entry.get("status")
            folder = root / label
            if entry_status == "UNTESTED":
                require(not complete, (label, "untested in complete index"))
                require(not (folder / "record.json").exists(), (label, "unexpected record"))
                outcomes[label] = "UNTESTED"
                continue
            require(entry_status in ("PASS", "FAIL", "BLOCKED"), (label, "status"))
            require(entry.get("sha256") == digest(folder / "record.json"), label)
            record = read(folder / "record.json")
            require(isinstance(record, dict), (label, "record type"))
            require(
                record.get("manifest_sha256") == index["manifest_sha256"]
                and record.get("key") == label,
                label,
            )
            require(record.get("status") == entry_status, label)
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
                require(base is not None and parent is not None, (label, "missing base branch"))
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
            require(isinstance(record.get("results"), dict), (label, "results type"))
            require(set(record["results"]) == wanted, "required comparisons")
            unreconstructible_fail = False
            for key, report in record["results"].items():
                require(isinstance(report, dict) and isinstance(report.get("sites"), dict), (label, key))
                require(set(report["sites"]) == set(SHAPES), "site list")
                for name, stat in report["sites"].items():
                    require(isinstance(stat, dict), (label, key, name))
                    require(
                        is_int(stat.get("n")) and stat["n"] == expected_count(name, n),
                        ("site count", key, name),
                    )
                    require(is_int(stat.get("over")), ("site over", key, name))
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
                            affine = None
                            if stat["over"] > 0:
                                unreconstructible_fail = True
                        elif name == "attention.probabilities":
                            lim = 1e-5
                            affine = None
                        else:
                            lim = None
                            affine = (2e-5, 2e-5)
                        verify_summary_only_site(stat, name, n, limit=lim, affine=affine)
                count = sum(
                    stat["over"] for name, stat in report["sites"].items() if not fp32 or name in V1
                )
                require(is_int(report.get("over")) and count == report["over"], "breach count")
                if not fp32:
                    checks[key] = not count
            if unreconstructible_fail:
                summary_only_nonpassing.append(label)
            require(checks == record["gates"], (label, "gates", checks, record["gates"]))
            require(record["status"] == ("PASS" if all(checks.values()) else "FAIL"), label)
            record_digests[label] = record["digests"]
            outcomes[label] = record["status"]
    required_total = len(outcomes)
    nonpassing = {k: v for k, v in outcomes.items() if v != "PASS"}
    failed_branches = sum(1 for v in outcomes.values() if v == "FAIL")
    blocked_branches = sum(1 for v in outcomes.values() if v == "BLOCKED")
    untested_branches = sum(1 for v in outcomes.values() if v == "UNTESTED")
    incomplete_branches = blocked_branches + untested_branches
    status = "FAIL" if failed_branches else "BLOCKED" if (not complete or incomplete_branches) else "PASS"
    repeat_info = None
    if repeat_summary is not None:
        require(complete and incomplete_branches == 0, "repeat on incomplete archive")
        repeat_info = verify_repeat(
            repeat_summary, m, index, required_total, base_labels, record_digests
        )
    all_22_from_disk = (
        complete
        and incomplete_branches == 0
        and logits_only_branches == 0
        and full_site_branches == required_total
    )
    if not complete or untested_branches:
        scope = "incomplete_interrupted"
        assurance_level = "incomplete_partial_recomputation"
    elif blocked_branches:
        scope = "incomplete_blocked"
        assurance_level = "incomplete_partial_recomputation"
    elif all_22_from_disk:
        scope = "full_disk_22_sites"
        assurance_level = "independently_reproduced_from_disk"
    elif repeat_info is not None and repeat_info["per_process_receipts_reconciled"]:
        scope = "partial_disk_logits_plus_reconciled_repeat_receipts"
        assurance_level = "independently_reconciled_receipts"
    elif repeat_info is not None:
        scope = "partial_disk_logits_plus_repeat_summary_only"
        assurance_level = "integrity_verified_summary_only"
    else:
        scope = "partial_disk_logits_only"
        assurance_level = "partial_disk_logits_recomputed"
    summary_only_verification = (
        dict(
            basis="recorded_internal_consistency_only_not_reconstructed",
            checked_fields=[
                "site_presence",
                "exact_per_site_causal_count_n",
                "finiteness_and_types",
                "order_0_le_p50_le_p99_le_max",
                "admissible_rms_bounds_max_over_sqrt_n_to_max",
                "abs_worst_signed_matches_max",
                "scalar_threshold_consistency_and_affine_minimum_bound",
                "optional_coordinate_domain_and_max_excess_consistency",
            ],
            unverified_without_arrays=[
                "independent_array_recomputation_of_21_omitted_sites",
                "independent_reconstruction_of_worst_and_max_excess_coordinates_on_omitted_sites",
                "true_local_affine_limits_for_unrecorded_entries",
            ],
        )
        if logits_only_branches > 0
        else None
    )
    sorted_summary_nonpassing = sorted(summary_only_nonpassing)
    return dict(
        mode="verify",
        status=status,
        complete=complete,
        manifest_sha256=index["manifest_sha256"],
        index_sha256=digest(root / "index.json"),
        **totals,
        nonpassing=nonpassing,
        coverage=dict(
            mode="verify",
            scope=scope,
            assurance_level=assurance_level,
            complete=complete,
            artifact_hashes_verified=True,
            raw_archives_verified=totals["trajectories"],
            all_22_sites_recomputed_from_disk=all_22_from_disk,
            full_site_branches=full_site_branches,
            logits_only_branches=logits_only_branches,
            failed_branches=failed_branches,
            blocked_branches=blocked_branches,
            untested_branches=untested_branches,
            branch_site_unit="branch_site_combinations_across_available_profiles",
            recomputed_site_comparisons=recomputed_site_comparisons,
            summary_only_intermediate_sites=summary_only_intermediate_sites,
            summary_only_nonpassing_branches=sorted_summary_nonpassing,
            recorded_summary_only_nonpassing_branches=sorted_summary_nonpassing,
            summary_only_verification=summary_only_verification,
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
        help="Enumerate even interrupted runs without numerical array verification",
    )
    p.add_argument(
        "--repeat",
        type=Path,
        default=None,
        help="Optional repeat summary.json receipt (reconciles sibling 00.json..09.json if present)",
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
        try:
            out = census(args.root) if args.census else verify(args.root, repeat_summary=args.repeat)
        except INTEGRITY_ERRORS as exc:
            print(f"recheck integrity error ({type(exc).__name__}): {exc}", file=sys.stderr)
            return 4
        print(json.dumps(out, indent=2, allow_nan=False))
        return exit_code(out)
    except Exception as exc:
        print(f"recheck internal error ({type(exc).__name__}): {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
