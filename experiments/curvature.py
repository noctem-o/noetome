"""One-row directional derivatives and finite readout decomposition. See docs/CURVATURE.md."""

import csv
import sys
from pathlib import Path

import numpy as np

from reference import fp64
from scripts.verify import PILOTS, save

MIX = "attention.mix.before_O"
POST = "residual.post"


def rms(x):
    return np.sqrt(x @ x / 64 + 1e-5)


def norm_tangent(x, dx, weight):
    r = rms(x)
    return weight * (dx - x * ((x @ dx) / (64 * r * r))) / r


def attention_tangent(base, block, layer, dx):
    # Only the last query, key and value have nonzero input tangents.
    u = norm_tangent(base["residual.pre"][-1, layer], dx, block["attention_norm"])
    dq, dk, dv = [(block["attention.w" + name] @ u).reshape(-1, 8) for name in "qkv"]
    theta = (len(base["logits"]) - 1) * np.array([1.0, 0.1, 0.01, 0.001])

    def rotate(x):
        a, b = x[:, ::2], x[:, 1::2]
        cs, sn = np.cos(theta), np.sin(theta)
        return np.stack((a * cs - b * sn, a * sn + b * cs), axis=-1).reshape(x.shape)

    def paired(x):
        return np.repeat(x, 2, axis=-2)

    q = base["attention.q.rotated"][-1, layer]
    k = paired(base["attention.k.rotated"][:, layer])
    v = paired(base["attention.v"][:, layer])
    p = base["attention.probabilities"][-1, layer]
    ds = np.einsum("hd,thd->ht", rotate(dq), k)
    ds[:, -1] += (q * paired(rotate(dk))).sum(axis=-1)
    ds /= np.sqrt(8.0)
    dp = p * (ds - (p * ds).sum(axis=-1, keepdims=True))
    dmix = np.einsum("ht,thd->hd", dp, v) + p[:, -1:] * paired(dv)
    return dx + block["attention.wo"] @ dmix.ravel()


def feedforward_tangent(base, block, layer, dx):
    du = norm_tangent(base["residual.attention"][-1, layer], dx, block["ffn_norm"])
    a, b = [base["ffn.w" + i][-1, layer] for i in "13"]
    da, db = [block["feed_forward.w" + i] @ du for i in "13"]
    sigma = 1.0 / (1.0 + np.exp(-a))
    dproduct = (sigma + a * sigma * (1.0 - sigma)) * da * b + (a * sigma) * db
    return dx + block["feed_forward.w2"] @ dproduct


def through_blocks(base, blocks, start, dx):
    for level in range(start, 5):
        dx = attention_tangent(base, blocks[level], level, dx)
        dx = feedforward_tangent(base, blocks[level], level, dx)
        yield dx


def tangent(base, blocks, layer, head):
    # The intervention is after mixing, before output projection.
    cols = slice(8 * head, 8 * head + 8)
    dx = -blocks[layer]["attention.wo"][:, cols] @ base[MIX][-1, layer, head]
    dx = feedforward_tangent(base, blocks[layer], layer, dx)
    return np.stack([dx, *through_blocks(base, blocks, layer + 1, dx)])


def measure(w, ids, layer, head, alpha):
    def edit(site, level, x):
        if site == MIX and level == layer:
            x[-1, head] *= 1.0 - alpha

    return fp64.evaluate(w, ids, edit)


def rows(w, ids, pilot, screen, curve):
    blocks = [fp64.block_weights(w, level) for level in range(5)]
    base = fp64.evaluate(w, ids)
    i, j = np.argsort(-base["logits"][-1])[:2]
    c = w["norm.weight"] * (w["output.weight"][i] - w["output.weight"][j])
    x = base[POST][-1, 4]
    r0 = rms(x)
    m0 = c @ x / r0
    g = c - m0 * x / (64 * r0)

    def margin(a):
        return a["logits"][-1, i] - a["logits"][-1, j]

    if abs(m0 - margin(base)) > 1.0e-11 or m0 <= 0 or (pilot == 3 and (i, j) != (346, 385)):
        raise ValueError("fixed readout")
    for layer in range(5):
        for head in range(8):
            focus = (pilot, layer, head) == (3, 0, 3)
            ts = tangent(base, blocks, layer, head)
            v = ts[-1]
            slope = g @ v / r0
            h = 1.0e-5
            plus, minus = [measure(w, ids, layer, head, a) for a in (h, -h)]
            diff = (plus[POST][-1, layer:] - minus[POST][-1, layer:]) / (2 * h)
            tangent_error = np.max(abs(diff - ts))
            slope_error = abs((margin(plus) - margin(minus)) / (2 * h) - slope)
            for dose in range(101) if focus else (100,):
                a = dose / 100
                obs = measure(w, ids, layer, head, a)
                z = obs[POST][-1, 4]
                r = rms(z)
                delta = z - x
                effect = margin(obs) - margin(base)
                linear = a * r0 * slope / r
                nonlinear = g @ (delta - a * v) / r
                penalty = -m0 * (r - r0 - x @ delta / (64 * r0)) / r
                affine = x + a * v
                prediction = c @ affine / rms(affine) - m0
                error = abs(effect - linear - nonlinear - penalty)
                record = dict(
                    pilot=pilot,
                    layer=layer,
                    head=head,
                    preferred=i,
                    other=j,
                    alpha=a,
                    slope=slope,
                    effect=effect,
                    affine_effect=prediction,
                    tangent_term=linear,
                    upstream_remainder=nonlinear,
                    norm_term=penalty,
                    closure_error=error,
                    tangent_error=tangent_error,
                    slope_error=slope_error,
                )
                if dose == 100:
                    screen.append(record.copy())
                if focus:
                    for k in range(5):
                        change = obs[POST][-1, k] - base[POST][-1, k]
                        for step in through_blocks(base, blocks, k + 1, change):
                            change = step
                        alt = x + change
                        record[f"exact_through_{k}"] = c @ alt / rms(alt) - m0
                    curve.append(record)


def main(root):
    root.mkdir(exist_ok=False, parents=True)
    w = fp64.weights()
    screen, curve = [], []
    for i, ids in enumerate(PILOTS):
        rows(w, ids, i, screen, curve)
    for name, records in [("screen", screen), ("curve", curve)]:
        with (root / (name + ".csv")).open("x") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    negative = [s for s in screen if s["slope"] < 0]
    flips = [s for s in negative if s["effect"] > 0]
    all_rows = screen + curve
    stats = dict(
        cases=len(screen),
        negative_slopes=len(negative),
        negative_to_positive=len(flips),
        positive_to_negative=sum(int(s["slope"] > 0 and s["effect"] < 0) for s in screen),
        affine_positive=sum(int(s["affine_effect"] > 0) for s in negative),
        largest_affine_effect_under_negative_slope=float(max(s["affine_effect"] for s in negative)),
        worst_tangent_check=float(max(s["tangent_error"] for s in screen)),
        worst_slope_check=float(max(s["slope_error"] for s in screen)),
        max_closure_error=float(max(s["closure_error"] for s in all_rows)),
        max_positive_norm_term=float(max(s["norm_term"] for s in all_rows)),
        max_full_prefix_error=float(max(abs(s["effect"] - s["exact_through_4"]) for s in curve)),
        selected=[{k: float(v) for k, v in curve[i].items()} for i in (52, 53, 100)],
    )
    ok = (
        len(screen) == 320
        and len(curve) == 101
        and stats["affine_positive"] == 0
        and all(np.isfinite(list(s.values())).all() for s in all_rows)
        and max(stats["worst_tangent_check"], stats["worst_slope_check"]) <= 1e-7
        and max(
            stats["max_closure_error"],
            stats["max_positive_norm_term"],
            stats["max_full_prefix_error"],
        )
        <= 1e-11
    )
    stats["diagnostic"] = "PASS" if ok else "FAIL"
    save(root / "summary.json", stats)
    print(stats)
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
