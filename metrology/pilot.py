"""Historical pilot 3 replication. This input cannot qualify a prospective gate."""

import argparse
import csv
import json
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from experiments.curvature import rms, tangent
from metrology import edits, effects, oracle, plan
from metrology.run import engines_and_weights, identity, publish, stamp
from reference import fp64

PAIR = [346, 385]
BRACKET = (0.52807680, 0.52807682)
STEPS = (1e-2, 2**-10, 1e-4, 1e-5, 2**-20, 1e-8, 2**-30)


def execute(root):
    root.mkdir(exist_ok=False, parents=True)
    ids = json.loads(Path("tests/fixtures/pilot-3.json").read_bytes())
    engines, w = engines_and_weights()
    doses = sorted(
        {i / 100 for i in range(101)} | {s * h for h in STEPS for s in (-1, 1)} | set(BRACKET)
    )
    publish(
        root / "plan.json",
        dict(tokens=ids, doses=doses, pair=PAIR, identity=identity(engines), utc=stamp()),
    )
    base = {k: e.run(ids, "full")[0] for k, e in engines.items()}
    base["r2"] = fp64.evaluate(w, ids)
    before = {k: a["logits"] for k, a in base.items()}
    if not all(np.argsort(-m[-1], kind="stable")[:2].tolist() == PAIR for m in before.values()):
        raise ValueError("fixed baseline pair")
    # Use the prior analytic chain rule for the tangent, then measure fresh paths.
    x = base["r2"]["residual.post"][-1, 4]
    v = tangent(base["r2"], [fp64.block_weights(w, layer) for layer in range(5)], 0, 3)[-1]
    c = w["norm.weight"] * (w["output.weight"][346] - w["output.weight"][385])
    m0 = float(c @ x / rms(x))
    slope = float((c - m0 * x / (64 * rms(x))) @ v / rms(x))
    affine = float(c @ (x + v) / rms(x + v) - m0)
    _, _, _, parent = oracle.evaluate(ids, PAIR)
    rows = []
    deltas = {}
    details = {}
    for alpha in doses:
        spec = dict(
            site=edits.MIX, operation="scale", layer=0, head=3, position=20, factor=1 - alpha
        )
        after = {k: edits.native(e, ids, spec, base[k])[0]["logits"] for k, e in engines.items()}
        after["r2"] = edits.reference(w, ids, spec)["logits"]
        mp = None
        if abs(alpha) in STEPS or alpha in (*BRACKET, 0.0, 0.52, 0.53, 1.0):
            _, _, _, mp = oracle.evaluate(ids, PAIR, spec)
        r = effects.estimate(before, after, PAIR, plan.DEADBAND, parent, mp)
        if mp:
            details[str(alpha)] = dict(readout=mp, effect=r["mpfr"])
        realized = float(np.float32(1 - alpha))
        realized_margin = edits.native(
            engines["fp64"], ids, dict(spec, factor=realized), base["fp64"]
        )[0]["logits"]
        treatment = effects.measurement(
            before["fp64"], realized_margin, PAIR, plan.DEADBAND["fp64"]
        )
        row = dict(alpha=alpha, factor=1 - alpha, fp32_factor=realized)
        for k, rk in r["estimates"].items():
            row[k] = rk["delta"]
            row[k + "_winner"] = rk["top_after"][0]
            row[k + "_margin"] = rk["m1"]
        row["strict_E"] = r["contrasts"]["strict"]["E"]
        row["phase64_E"] = r["contrasts"]["phase64"]["E"]
        row["dose_component"] = treatment["delta"] - row["fp64"]
        row["mpfr"] = r["mpfr"]["delta"] if mp else None
        rows.append(row)
        deltas[alpha] = row
    with (root / "pilot.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    steps = []
    for h in STEPS:
        item = dict(step=h)
        for k in (*before, "mpfr"):
            with localcontext() as ctx:
                ctx.prec = 96

                def outcome(a):
                    if k == "mpfr":
                        return Decimal(details[str(a)]["effect"]["decimal"])
                    return Decimal.from_float(deltas[a][k])

                plus, minus = outcome(h), outcome(-h)
                step = Decimal.from_float(h)
                item[k] = dict(
                    slope=float((plus - minus) / (2 * step)),
                    curvature=float((plus + minus) / (step**2)),
                )
        steps.append(item)
    selected = {str(a): deltas[a] for a in (0.0, 0.52, 0.53, *BRACKET, 1.0)}
    result = dict(
        historical=True,
        points=len(rows),
        baseline_margins={k: deltas[0.0][k + "_margin"] for k in before},
        grid_winners={
            k: sorted(
                {r[k + "_winner"] for r in rows if r["alpha"] in {i / 100 for i in range(101)}}
            )
            for k in before
        },
        analytic_r2=slope,
        affine_effect=affine,
        steps=steps,
        selected=selected,
        max_effect_gap=max(abs(v["effect"]["fp64_minus_mp"]) for v in details.values()),
        max_precision_change=max(v["effect"]["convergence"] for v in details.values()),
    )
    tests = dict(
        positive_baseline=bool(m0 > 0),
        negative_slope=bool(slope < 0 and abs(steps[-1]["mpfr"]["slope"] - slope) < 1e-10),
        negative_affine=bool(affine < 0),
        signs=bool(
            all(
                deltas[0.52][k] < 0 < deltas[0.53][k] and deltas[1.0][k] > 0
                for k in (*before, "mpfr")
            )
        ),
        bracket=bool(
            all(
                deltas[BRACKET[0]][k] < 0 < deltas[BRACKET[1]][k]
                for k in ("mpfr", "r2", "fp64")
            )
        ),
        precision=bool(
            result["max_effect_gap"] <= plan.EFFECT
            and result["max_precision_change"] <= 4 * plan.CONVERGENCE
        ),
    )
    publish(root / "mpfr.json", dict(base=parent, doses=details))
    result.update(checks=tests, status="PASS" if all(tests.values()) else "FAIL")
    publish(root / "pilot.json", result)
    print(result["status"], tests)
    return int(not all(tests.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    raise SystemExit(execute(p.parse_args().root))
