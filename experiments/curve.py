"""A/C. Identified fourth prompt, dense doses and rounding sensitivity."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from noetome.engine import Engine
from noetome.experiment import check_edit, prepare
from reference import fp64
from scripts.verify import PILOTS, save

SITE = "attention.mix.before_O"
IDS = PILOTS[3]
PAIR = (346, 385)


def measure(engine, weights, ids, layer, head, alpha, pair):
    factor = 1.0 - alpha
    if engine is None:

        def edit(site, level, x):
            if site == SITE and level == layer:
                x[-1, head] *= factor

        y = fp64.evaluate(weights, ids, edit)["logits"][-1]
    else:
        spec = dict(
            site=SITE, layer=layer, position=len(ids) - 1, head=head, operation="scale", factor=factor
        )
        e, _ = prepare(engine, ids, spec, len(ids) - 1)
        y = engine.run(ids, edit=e)[0]["logits"][-1]
        check_edit(e, None)
    return float(y[pair[0]]), float(y[pair[1]]), int(np.argmax(y))


def subtract(reading):
    return reading[0] - reading[1]


def response(root, weights):
    slopes = []
    data = []
    report = {}
    for name, engine in (
        ("strict", Engine()),
        ("FP64", None),
        ("reverse", Engine(profile="reverse")),
    ):

        def read(alpha):
            return measure(engine, weights, IDS, 0, 3, alpha, PAIR)

        base = subtract(read(0.0))
        for step in [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8]:
            plus, minus = subtract(read(step)), subtract(read(-step))
            slope = (plus - minus) / (2 * step)
            cast = float if engine is None else np.float32
            realized = float(cast(1 + step)) - float(cast(1 - step))
            slopes.append(
                (
                    name,
                    step,
                    plus,
                    minus,
                    realized,
                    slope,
                    (plus - minus) / realized if realized else None,
                )
            )
            if step == 1.0e-4:
                local = slope
        effects = []
        for i in range(101):
            alpha = i / 100
            reading = read(alpha)
            margin = subtract(reading)
            actual = margin - base
            effects.append(actual)
            data.append(
                (name, alpha, *reading, margin, actual, local * alpha, actual - local * alpha)
            )
        first = next((i / 100 for i, v in enumerate(effects[1:], 1) if v > 0), None)
        entry = dict(
            baseline=base,
            local=local,
            d52=effects[52],
            d53=effects[53],
            full=effects[100],
            first_positive=first,
            replicated=local < 0 and effects[52] < 0 < effects[53] and effects[100] > 0,
            binary=engine.binary_hash if engine else "NumPy FP64",
        )
        if engine is None and entry["replicated"]:
            lo, hi = 0.52, 0.53
            for step in range(30):
                mid = (lo + hi) / 2
                if subtract(read(mid)) > base:
                    hi = mid
                else:
                    lo = mid
            entry["sampled_bracket"] = [lo, hi]
        report[name] = entry
    for file, fields, rows in (
        (
            "curve.csv",
            "profile,alpha,logit346,logit385,winner,margin,effect,prediction,departure",
            data,
        ),
        ("steps.csv", "profile,step,m_plus,m_minus,factor_span,slope_nominal,slope_realized", slopes),
    ):
        with (root / file).open("x") as f:
            writer = csv.writer(f)
            writer.writerow(fields.split(","))
            writer.writerows(rows)
    save(root / "response.json", report)
    return report


def screen(root, weights):
    """Exploratory replication of all 320 challenges. Pair fixed from R2 for both paths."""
    engine = Engine()
    rows = []
    for i, ids in enumerate(PILOTS):
        baseline = fp64.evaluate(weights, ids)["logits"][-1]
        pair = tuple(map(int, np.argsort(-baseline)[:2]))
        for layer in range(5):
            for head in range(8):

                def read(a, profile=None):
                    return subtract(measure(profile, weights, ids, layer, head, a, pair))

                slope = (read(0.0001) - read(-0.0001)) / 0.0002
                m0 = float(baseline[pair[0]] - baseline[pair[1]])
                m32 = read(0.0, engine)
                for a in (0.1, 0.5, 1.0):
                    delta = read(a) - m0
                    delta32 = read(a, engine) - m32
                    rows.append((i, layer, head, *pair, a, a * slope, delta, delta32))
    with (root / "screen.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            "pilot,layer,head,preferred,other,alpha,predicted,effect64,effect32".split(",")
        )
        writer.writerows(rows)
    result = {}
    for a in (0.1, 0.5, 1.0):
        x, y, z = np.array([r[-3:] for r in rows if r[5] == a]).T

        def rank(v):
            return np.argsort(np.argsort(abs(v)))

        xx, yy = abs(x.reshape(8, 40)), abs(y.reshape(8, 40))
        top = yy.argmax(axis=1)
        result[str(a)] = {
            "cases": len(x),
            "wrong_sign": int((x * y < 0).sum()),
            "wrong_sign_above_0.01": int(((x * y < 0) & (abs(y) > 0.01)).sum()),
            "median_abs_error": float(np.median(abs(x - y))),
            "rank_rho": float(np.corrcoef(rank(x), rank(y))[0, 1]),
            "same_top": int((xx.argmax(axis=1) == top).sum()),
            "top2_recall_count": int((np.argsort(xx, axis=1)[:, -2:] == top[:, None]).sum()),
            "max_strict_effect_gap": float(abs(y - z).max()),
        }
    save(root / "screen.json", result)
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=False)
    weights = fp64.weights()
    observed = response(root, weights)
    print(json.dumps(observed, indent=2), flush=True)
    print(screen(root, weights), flush=True)
    sys.exit(int(not all(e["replicated"] for e in observed.values())))
