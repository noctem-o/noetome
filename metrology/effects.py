"""Signed effects, decision changes and diagnostics of subtractive cancellation."""

from decimal import Decimal, localcontext

import numpy as np


def sign(x, resolution):
    return "positive" if x > resolution else "negative" if x < -resolution else "unresolved"


def quantiles(x):
    return [float(v) for v in np.quantile(abs(x), [0.5, 0.99, 1], method="inverted_cdf")]


def measurement(base, edit, pair, deadband):
    before = base[-1].astype(np.float64)
    after = edit[-1].astype(np.float64)
    i, j = pair
    m0 = float(before[i]) - float(before[j])
    m1 = float(after[i]) - float(after[j])
    delta = m1 - m0
    order = np.argsort(-after, kind="stable")
    initial = np.argsort(-before, kind="stable")
    a, b = (int(np.where(order == k)[0][0]) for k in pair)
    return dict(
        m0=m0,
        m1=m1,
        delta=delta,
        absolute=abs(delta),
        sign=sign(delta, deadband),
        cancellation=None if delta == 0 else (abs(m0) + abs(m1)) / abs(delta),
        top_before=initial[:2].tolist(),
        top_after=order[:2].tolist(),
        pair_ranks=[a, b],
        rank_slots=int((order != initial).sum()),
        logit_delta_abs=quantiles(after - before),
    )


def mp_effect(base_mp, edit_mp):
    result = {}
    with localcontext() as ctx:
        ctx.prec = 96
        for key in ("p200", "p256"):
            a, b = map(Decimal, base_mp[key])
            c, d = map(Decimal, edit_mp[key])
            result[key] = (c - d) - (a - b)
        return dict(
            delta=float(result["p200"]),
            decimal=str(result["p200"]),
            convergence=float(abs(result["p200"] - result["p256"])),
        )


def estimate(base, edited, pair, deadband, base_mp=None, edit_mp=None):
    estimates = {}
    for key in ("strict", "phase64", "fp64", "r2"):
        estimates[key] = measurement(base[key], edited[key], pair, deadband[key])
    ref = estimates["fp64"]["delta"]
    contrasts = {}
    # Difference in differences, over the complete logits as well as the fixed margin.
    target = edited["fp64"] - base["fp64"]
    for key in ("strict", "phase64", "r2"):
        residual = edited[key].astype(np.float64) - base[key].astype(np.float64) - target
        e = estimates[key]["delta"] - ref
        err0 = estimates[key]["m0"] - estimates["fp64"]["m0"]
        err1 = estimates[key]["m1"] - estimates["fp64"]["m1"]
        contrasts[key] = dict(
            E=e,
            absolute=abs(e),
            baseline_error=err0,
            edited_error=err1,
            relative=None if abs(ref) <= deadband["fp64"] else abs(e / ref),
            all_logits_abs=quantiles(residual),
            max_index=list(map(int, np.unravel_index(abs(residual).argmax(), residual.shape))),
        )
    result = dict(pair=pair, estimates=estimates, contrasts=contrasts)
    if edit_mp is not None:
        mp = mp_effect(base_mp, edit_mp)
        for k, r in estimates.items():
            mp[k + "_minus_mp"] = float(Decimal.from_float(r["delta"]) - Decimal(mp["decimal"]))
        result["mpfr"] = mp
    return result
