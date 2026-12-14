"""All-entry discrepancies with explicit causal domains. No implicit relative floor."""

import math

import numpy as np

from metrology.oracle import NAMES, shape

PROB = NAMES[9]
MANDATORY = {1, 2, 12, 13, 14, 19, 20, 21}
POSITION = (0, 1, 32, 128, 256, 384, 512)
MAGNITUDE = (1e-7, 1e-3, 0.1, 1.0, 10.0)


def validate(arrays, n, dtype):
    if set(arrays) != set(NAMES):
        raise ValueError("all 22 sites required")
    for i, k in enumerate(NAMES):
        x = arrays[k]
        if x.shape != shape(i, n) or x.dtype != dtype or not np.isfinite(x).all():
            raise ValueError(f"shape, precision or finiteness at {k}")
        if i in (8, 9):
            for t in range(n - 1):
                if x[t, ..., t + 1 :].view(f"u{x.itemsize}").any():
                    raise ValueError(f"nonzero or negative-zero causal tail at {k}")
    p = arrays[PROB]
    if (p < 0).any():
        raise ValueError("negative probability")
    return float(np.max(abs(p.sum(axis=-1, dtype=np.float64) - 1.0)))


def ordered(site, idx):
    # At a given time and layer, scores -> probabilities -> mix for EACH head.
    if site in (0, 20, 21):
        return (idx[0], -1 if site == 0 else 5, site, 0, 0)
    if 8 <= site <= 10:
        return (idx[0], idx[1], 8, idx[2], site)
    return (idx[0], idx[1], site, 0, 0)


def valid(x, i):
    if i in (8, 9):
        return x.transpose(0, 3, 1, 2)[np.tri(len(x), dtype=bool)].reshape(-1)
    return x.reshape(-1)


def distribution(delta, i):
    x = valid(delta, i)
    if not np.isfinite(x).all() or x.size == 0:
        raise ValueError("nonfinite or missing discrepancy")
    q = [math.ceil(f * x.size) - 1 for f in (0.50, 0.99)]
    p = np.abs(x)
    p.partition(q)
    return dict(
        n=int(x.size),
        mean=float(np.mean(x)),
        rms=float(np.sqrt(np.mean(np.square(x)))),
        p50=float(p[q[0]]),
        p99=float(p[q[1]]),
    )


def details(i, delta, ref):
    # Counts and sums of squares are mergeable without averaging means of unequal bins.
    n = len(delta)
    sq = np.square(delta)
    by_t = sq.sum(axis=tuple(range(1, sq.ndim)))
    sizes = 40 * (np.arange(n) + 1) if i in (8, 9) else np.full(n, sq.size // n)
    positions = [
        [int(sizes[a:b].sum()), float(by_t[a:b].sum())] for a, b in zip(POSITION, POSITION[1:])
    ]
    layers = (
        []
        if i in (0, 20, 21)
        else [[int(sizes.sum() // 5), float(sq[:, layer].sum())] for layer in range(5)]
    )
    bins = np.searchsorted(MAGNITUDE, np.abs(valid(ref, i)), side="right")
    count = np.bincount(bins, minlength=6)
    sums = np.bincount(bins, weights=valid(sq, i), minlength=6)
    return dict(
        position=positions,
        layer=layers,
        magnitude=list(map(list, zip(count.tolist(), sums.tolist(), strict=True))),
    )


def first_hit(records, kind, mask, locate):
    if np.any(mask):
        idx = np.unravel_index(mask.argmax(), mask.shape)
        item = locate(idx)
        rank = ordered(NAMES.index(item["site"]), idx)
        if kind not in records or rank < records[kind][0]:
            records[kind] = (rank, item)


def compare(candidate, reference, limits, *, low=None, f32=False, stratify=False):
    """Use (x-hi)-lo for P200. The absolute limit includes zero, and equality passes."""
    if set(candidate) != set(reference) or set(candidate) != set(NAMES):
        raise ValueError("incomplete comparison")
    sites = {}
    first = {}
    for i, k in enumerate(NAMES):
        a, b = candidate[k], reference[k]
        if a.shape != b.shape or b.dtype != np.float64:
            raise ValueError(f"invalid comparator shape or dtype at {k}")
        delta = np.subtract(a, b, dtype=np.float64)
        if low is not None:
            delta -= low[k]
        absolute = np.abs(delta)

        def locate(idx):
            return dict(
                site=k,
                index=list(map(int, idx)),
                candidate=float(a[idx]),
                reference=float(b[idx]),
                reference_low=0.0 if low is None else float(low[k][idx]),
                signed=float(delta[idx]),
            )

        valid_mask = (
            np.tril(np.ones((a.shape[0], a.shape[0]), dtype=bool))[:, None, None, :]
            if i in (8, 9)
            else None
        )
        if f32:
            limit = 1e-5 if i == 9 else (5e-5 if i == 21 else 2e-5) + 2e-5 * np.abs(b)
            rounded_mask = a.view("<u4") != b.astype("<f4").view("<u4")
            if valid_mask is not None:
                rounded_mask = rounded_mask & valid_mask
            first_hit(first, "rounded", rounded_mask, locate)
        else:
            limit = limits[k]
        exceed = absolute > limit
        tenth = absolute > limit * 0.1
        if valid_mask is not None:
            exceed = exceed & valid_mask
            tenth = tenth & valid_mask
        abs_masked = np.where(valid_mask, absolute, -np.inf) if valid_mask is not None else absolute
        arg = np.unravel_index(int(np.argmax(abs_masked)), a.shape)
        excess = absolute - limit
        excess_masked = np.where(valid_mask, excess, -np.inf) if valid_mask is not None else excess
        ex_arg = np.unravel_index(int(np.argmax(excess_masked)), a.shape)
        ex_limit = float(limit[ex_arg]) if np.ndim(limit) else float(limit)
        max_excess = locate(ex_arg)
        max_excess.update(
            limit=ex_limit,
            excess=float(excess[ex_arg]),
            exceeded=bool(exceed[ex_arg]),
        )
        record = distribution(delta, i)
        record.update(
            max=float(absolute[arg]),
            worst=locate(arg),
            worst_criterion="max_abs",
            max_excess=max_excess,
        )
        if f32 and i in MANDATORY:
            first_hit(first, "mandatory", exceed, locate)
        first_hit(first, "material", exceed, locate)
        first_hit(first, "tenth", tenth, locate)
        record["over"] = int(np.count_nonzero(exceed))
        if stratify:
            record.update(details(i, delta, b))
        sites[k] = record
    count = sum(v["n"] for v in sites.values())
    n = len(reference["logits"])
    if count != 7220 * n + 40 * n * (n + 1):
        raise ValueError("wrong number of comparisons")
    return dict(
        entries=count,
        sites=sites,
        first={k: v for k, (_, v) in first.items()},
        over=sum(r["over"] for i, r in enumerate(sites.values()) if not f32 or i in MANDATORY),
    )


def convergence(gaps, tol):
    stats = {}
    first = {}
    for i, k in enumerate(NAMES):
        g = gaps[k]
        idx = np.unravel_index(g.argmax(), g.shape)
        r = distribution(g, i)
        r.update(max=float(g[idx]), index=list(map(int, idx)), over=int((g > tol).sum()))
        first_hit(
            first,
            "material",
            g > tol,
            lambda hit: dict(site=k, index=list(map(int, hit)), gap=float(g[hit])),
        )
        stats[k] = r
    return dict(
        sites=stats,
        over=sum(r["over"] for r in stats.values()),
        first={k: v for k, (_, v) in first.items()},
    )


def ranks(a, b):
    # Stable descending, ties by lower ID. Intervals use v1 allowances diagnostically.
    ra = np.argsort(-a, axis=-1, kind="stable")
    rb = np.argsort(-b, axis=-1, kind="stable")
    winner = rb[:, 0]
    rows = np.arange(len(b))
    gaps = b[rows, winner, None] - b
    radii = 5e-5 + 2e-5 * np.abs(b)
    overlap = gaps <= radii + radii[rows, winner, None]
    overlap[rows, winner] = False
    changes = np.flatnonzero(ra[:, 0] != winner)
    contested = overlap.any(axis=1)
    return dict(
        changed_slots=int((ra != rb).sum()),
        unresolved_rows=int(contested.sum()),
        changes=[
            dict(
                position=int(t),
                winner=int(ra[t, 0]),
                reference=int(winner[t]),
                gap=float(gaps[t, ra[t, 0]]),
                competitor_overlap=bool(overlap[t, ra[t, 0]]),
                row_overlap=bool(contested[t]),
            )
            for t in changes
        ],
    )


def mechanisms(strict, ref, weights):
    """Conditional final-RMS decomposition and fixed-input dot conditioning."""
    x, y = [z["residual.post"][:, 4].astype(np.float64) for z in (strict, ref)]
    w = weights["norm.weight"]
    sx = 1 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)
    sy = 1 / np.sqrt((y * y).mean(axis=-1, keepdims=True) + 1e-5)
    parts = {
        "input": (x - y) * w * sy,
        "scale": x * w * (sx - sy),
        "local": strict["final.rms"] - x * w * sx,
    }
    total = strict["final.rms"] - ref["final.rms"]
    reconstructed = sum(parts.values())
    probabilities = ref[PROB]
    actual = strict[PROB]
    # The per-row maxima here are independent of structural zeros.
    peak = probabilities.max(axis=-1)
    errors = np.max(np.abs(actual - probabilities), axis=-1)
    sharp = peak >= 0.9
    small = (probabilities > 0) & (probabilities < 1e-7) & (actual > 0)
    log_diff = np.log(actual[small].astype(np.float64)) - np.log(probabilities[small])
    observed = strict["logits"]
    discrepancy = observed - ref["logits"]
    t, i = map(int, np.unravel_index(abs(discrepancy).argmax(), discrepancy.shape))
    products = strict["final.rms"][t].astype(float) * weights["output.weight"][i]
    local = math.fsum(products)
    absolute = math.fsum(abs(products))
    return dict(
        norm=dict(
            input_sse=(np.square(x - y).sum(axis=0)).tolist(),
            output_sse=(np.square(total).sum(axis=0)).tolist(),
            parts_sse={k: float(np.square(v).sum()) for k, v in parts.items()},
            closure=float(abs(total - reconstructed).max()),
        ),
        attention=[
            dict(
                rows=int(m.sum()),
                sse=float(np.square(errors[m]).sum()),
                max=float(errors[m].max(initial=0)),
            )
            for m in (~sharp, sharp)
        ],
        lost=int(np.count_nonzero((actual == 0) & (probabilities > 0))),
        tiny_positive=dict(
            n=log_diff.size,
            max=float(np.max(abs(log_diff), initial=0)),
            sse=float(log_diff @ log_diff),
        ),
        dot=dict(
            index=[t, i],
            signed=float(discrepancy[t, i]),
            sum_abs=absolute,
            sum=local,
            cancellation=None if not local else absolute / abs(local),
            local=float(observed[t, i]) - local,
            propagated=local - float(ref["logits"][t, i]),
        ),
    )
