"""Frozen v1 rules. Negative results and indices are data, not exceptions to skip."""

import numpy as np

from .trace import GLOBAL, SITES

RESIDUAL = {1, 2, 12, 13, 14, 19, 20}
PROB = SITES[9]


def timeline(site, idx):
    t = idx[0]
    if site in GLOBAL:
        return (t, -1 if site == 0 else 5, site, 0, 0)
    if 8 <= site <= 10:
        return (t, idx[1], 8, idx[2], site)
    return (t, idx[1], site, 0, 0)


def locate(site, idx, actual, ref):
    return dict(
        site=SITES[site],
        index=list(map(int, idx)),
        candidate=float(actual[idx]),
        reference=float(ref[idx]),
    )


def first_difference(actual, reference):
    """First FP32 bit mismatch, including signed zero, in execution order."""
    found = []
    if actual.keys() != reference.keys():
        raise ValueError("different site sets")
    for name, a in actual.items():
        i = SITES.index(name)
        b = reference[name]
        if a.shape != b.shape:
            raise ValueError(f"wrong shape at {name}")
        if a.dtype != np.float32 or b.dtype != np.float32:
            raise ValueError("bit comparisons require fp32")
        bad = a.view(np.uint32) != b.view(np.uint32)
        if np.any(bad):
            idx = np.unravel_index(bad.argmax(), a.shape)
            entry = locate(i, idx, a, b)
            entry.update(candidate_hex=a[idx].tobytes().hex(), reference_hex=b[idx].tobytes().hex())
            found.append((timeline(i, idx), entry))
    return min(found, key=lambda x: x[0])[1] if found else None


def allowances(ref, site):
    return (5.0e-5 if site == 21 else 2.0e-5) + 2.0e-5 * np.abs(ref)


def decisions(actual, reference):
    changes = []
    unresolved = []
    failures = []
    ranks_changed = 0
    for t, (a, b) in enumerate(zip(actual, reference, strict=True)):
        i, j = int(np.argmax(b)), int(np.argmax(a))
        limits = allowances(b, 21)
        gaps = b[i] - b
        competitors = np.flatnonzero((gaps <= limits[i] + limits) & (np.arange(len(a)) != i))
        if competitors.size:
            unresolved.append(
                dict(
                    position=t,
                    winner=i,
                    overlap=competitors.tolist(),
                    gaps=gaps[competitors].tolist(),
                )
            )
        if i != j:
            changes.append(dict(position=t, reference=i, candidate=j, gap=float(gaps[j])))
            if j not in competitors:
                failures.append(t)
        rb = np.argsort(-b, kind="stable")
        ra = np.argsort(-a, kind="stable")
        ranks_changed += int((ra != rb).sum())
    return dict(
        changed_winners=changes,
        unresolved=unresolved,
        failed=failures,
        changed_rank_positions=ranks_changed,
    )


def ordered_integer(a):
    # Equal zeroes map to one point. Sign-bit ordering is reversed for negatives.
    bits = a.astype("<f4", copy=False).view("<i4").astype(np.int64)
    return np.where(bits < 0, -2147483648 - bits, bits)


def statistics(site, a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"bad numerical array {SITES[site]}")
    index = None
    if site in (8, 9):
        # Exclude structural padding from statistics. Recover original indices.
        mask = np.broadcast_to(np.tri(len(a), dtype=bool)[:, None, None, :], a.shape)
        if np.any(a[~mask] != 0) or np.any(b[~mask] != 0):
            raise ValueError(f"invalid causal tail at {SITES[site]}")
        index = np.flatnonzero(mask)
        x, y = a[mask], b[mask]
    else:
        x, y = a.ravel(), b.ravel()

    def at(i):
        return np.unravel_index(i if index is None else index[i], a.shape)

    diff = np.abs(x - y)
    ulps = np.abs(ordered_integer(x) - ordered_integer(y))
    worst = diff.argmax()
    p50, p99 = np.quantile(diff, [0.5, 0.99])
    result = {
        "count": len(diff),
        "max": float(diff[worst]),
        "worst": locate(site, at(worst), a, b),
        "rms": float(np.sqrt(np.mean(diff**2))),
        "p50": float(p50),
        "p99": float(p99),
        "sign_changes": int(((x < 0) != (y < 0)).sum()),
        "max_ulp": int(ulps.max()),
        "worst_ulp_index": list(map(int, at(ulps.argmax()))),
    }
    limit = allowances(y, site) if site != 9 else 1.0e-5
    bad = np.flatnonzero(diff > limit)
    result["breaches"] = len(bad)
    if len(bad):
        result["first_breach"] = locate(site, at(bad[0]), a, b)
        result["worst_excess"] = locate(site, at((diff - limit).argmax()), a, b)
    if site == 9:
        tiny = (y > 0) & (y < 1.0e-7)
        good = tiny & (x > 0)
        logs = np.abs(np.log(x[good].astype(float)) - np.log(y[good]))
        missing = tiny & (x == 0)
        if missing.any():
            lost = np.flatnonzero(missing)[y[missing].argmax()]
            result["largest_lost_probability"] = locate(site, at(lost), a, b)
        if len(logs):
            worstlog = np.flatnonzero(good)[logs.argmax()]
            result["worst_log_entry"] = locate(site, at(worstlog), a, b)
        result.update(
            minimum=float(x.min()),
            tiny_count=int(tiny.sum()),
            fp32_zeros=int((tiny & (x == 0)).sum()),
            max_tiny_log_gap=float(logs.max(initial=0.0)),
            sum_error=float(np.max(np.abs(a.sum(axis=-1, dtype=float) - 1))),
            reference_sum_error=float(np.max(np.abs(b.sum(axis=-1, dtype=float) - 1))),
            reference_minimum=float(y.min()),
        )
    return result


def evaluate(a, b, pilot):
    if set(a) != set(SITES) or a.keys() != b.keys():
        raise ValueError("missing comparison cut")
    stats = {}
    breaches = []
    alarms = []
    fail = []
    for i, key in enumerate(SITES):
        row = statistics(i, a[key], b[key])
        stats[key] = row
        if row["breaches"]:
            first = row["first_breach"]
            breaches.append((timeline(i, first["index"]), first))
            if i in RESIDUAL or i == 21 or (i == 9 and pilot):
                fail.append(key)
            else:
                alarms.append(key)
        if i == 9 and (
            min(row["minimum"], row["reference_minimum"]) < 0
            or max(row["sum_error"], row["reference_sum_error"]) > 1e-5
        ):
            fail.append("probability invariant")
        if i == 0 and row["max"] != 0:
            fail.append("embedding identity")
    ranks = decisions(a["logits"], b["logits"])
    if ranks["failed"]:
        fail.append("winner")
    return dict(
        sites=stats,
        decisions=ranks,
        alarms=alarms,
        failures=fail,
        first_breach=min(breaches, key=lambda pair: pair[0])[1] if breaches else None,
    )
