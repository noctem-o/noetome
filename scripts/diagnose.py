"""Localise a numerical failure without changing a single acceptance bound."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from noetome.compare import RESIDUAL, allowances, first_difference, timeline
from noetome.engine import Engine
from noetome.trace import SITES
from reference import fp64, r1


def output_at(state, x):
    return fp64.readout(state, x)[1]


def explain(path, w, engine):
    rec = json.loads(path.read_text())
    ids = rec["ids"]
    a, _ = engine.run(ids, "full")
    upstream, _ = r1.run(ids)
    if first_difference(a, upstream):
        raise ValueError("investigate strict bit discrepancy before tracing precision")
    b = fp64.evaluate(w, ids)
    failed = []
    for i in sorted(RESIDUAL | {21}):
        name = SITES[i]
        bad = np.argwhere(abs(a[name] - b[name]) > allowances(b[name], i))
        for idx in bad:
            failed.append((timeline(i, idx), name, tuple(map(int, idx))))
    failed.sort()
    if not failed:
        raise ValueError("no reproducible mandatory discrepancy")
    # Deterministic change of one condition only. Use the measured rounded phase
    # in the FP64 operations, with the same inputs and reduction order otherwise.
    pairs = engine.phases()[: len(ids)].astype(float)
    phase = pairs[..., 0] + 1j * pairs[..., 1]
    hybrid = fp64.evaluate(w, ids, phase_override=phase)
    # Independent long double inputs and phase. BLAS is not used for float128 here.
    wide = {k: v.astype(np.longdouble) for k, v in w.items()}
    accurate = np.exp(
        np.clongdouble(1j)
        * np.outer(
            np.arange(len(ids), dtype=np.longdouble),
            np.longdouble(10) ** (-np.arange(4, dtype=np.longdouble)),
        )
    )
    extended = fp64.evaluate(wide, ids, phase_override=accurate, wide=True)
    info = {
        "fixture": rec["fixture"],
        "alarms": rec["alarms"],
        "strict_equals_R1": True,
        "first_alarm": rec["first_breach"],
        "longdouble_mantissa": np.finfo(np.longdouble).nmant + 1,
        "max_R2_vs_wide": float(np.max(np.abs(b["logits"] - extended["logits"]))),
        "max_R3_vs_R2": float(np.max(np.abs(a["logits"] - b["logits"]))),
        "max_R3_vs_phase_hybrid": float(np.max(np.abs(a["logits"] - hybrid["logits"]))),
        "mandatory": [],
    }
    for _, name, idx in failed:
        i = SITES.index(name)
        x = float(a[name][idx])
        y = float(b[name][idx])
        bound = float(allowances(b[name][idx], i))
        row = {
            "site": name,
            "index": idx,
            "strict": x,
            "R2": y,
            "error": x - y,
            "limit": bound,
            "excess": abs(x - y) - bound,
            "extended": float(extended[name][idx]),
            "phase_only_change": float(hybrid[name][idx]) - y,
        }
        info["mandatory"].append(row)
    # Separate rounding of frequency, angle multiplication, trig output and libm.
    # The first two conditions are constructed in the same order as run.c for
    # exponents 0, 1/4, 1/2, 3/4, with exactly representable integer roots.
    pos = np.arange(len(ids))[:, None]
    freq = 1.0 / np.array([1.0, 10.0, 100.0, 1000.0])
    angles = pos * freq.astype("f").astype(float)
    rounded = angles.astype("f").astype(float)
    rounded_trig = np.exp(1j * rounded).astype(np.complex64).astype(np.complex128)
    stages = [
        ("frequency32", np.exp(1j * angles)),
        ("angle32", np.exp(1j * rounded)),
        ("trig32", rounded_trig),
        ("libm32", phase),
    ]
    for what, phases in stages:
        test = fp64.evaluate(w, ids, phase_override=phases) if what != "libm32" else hybrid
        for row in info["mandatory"]:
            row.setdefault("phase_response", {})[what] = (
                float(test[row["site"]][tuple(row["index"])]) - row["R2"]
            )
    for pair in range(4):
        phases = np.exp(1j * (pos * freq))
        phases[:, pair] = phase[:, pair]
        test = fp64.evaluate(w, ids, phase_override=phases)
        for row in info["mandatory"]:
            row.setdefault("one_pair_response", []).append(
                float(test[row["site"]][tuple(row["index"])]) - row["R2"]
            )

    # Telescoping decomposition. Clamp a full boundary to observed strict values
    # and evaluate the remaining operations in FP64. Only one clamp per run.
    def clamp(site, layer):
        def replace(s, level, x):
            if s == site and level == layer:
                x[...] = a[s][:, level]

        return fp64.evaluate(w, ids, replace)["logits"]

    logit_rows = [row for row in info["mandatory"] if row["site"] == "logits"]
    if logit_rows:
        values = [("FP64", b["logits"])]
        for level in range(5):
            values.append((f"block{level}.mix", clamp("attention.mix.before_O", level)))
            head_and_input = a["residual.pre"][:, level].astype(float)
            cut = fp64.finish(
                head_and_input,
                a["attention.mix.before_O"][:, level].astype(float),
                fp64.block_weights(w, level),
            )["residual.post"]

            def replace(site, layer, x):
                if layer == level + 1 and site == "residual.pre":
                    x[...] = cut

            values.append(
                (
                    f"block{level}.mix_and_input",
                    fp64.evaluate(w, ids, replace)["logits"] if level < 4 else output_at(w, cut),
                )
            )
            values.append(
                (
                    f"block{level}.post",
                    clamp("residual.pre", level + 1)
                    if level < 4
                    else output_at(w, a["residual.post"][:, 4].astype(float)),
                )
            )
        values.extend(
            [
                ("norm", a["final.rms"].astype(float) @ w["output.weight"].T),
                ("sequential_classifier", a["logits"]),
            ]
        )
        for row in logit_rows:
            t, i = row["index"]
            readings = [(key, float(arr[t, i])) for key, arr in values]
            row["clamp_logits"] = dict(readings)
            row["increments"] = {
                key: x - readings[j - 1][1] for j, (key, x) in enumerate(readings) if j
            }
            terms = [
                Fraction(float(x)) * Fraction(float(y))
                for x, y in zip(a["final.rms"][t], w["output.weight"][i], strict=True)
            ]
            exact = sum(terms)
            rounding = abs(exact - Fraction(row["strict"]))
            gamma_bound = Fraction(64, 2**24 - 64) * sum(map(abs, terms))
            if rounding > gamma_bound:
                raise ArithmeticError("dot outside its exact same-input bound")
            row.update(
                exact_classifier=float(exact),
                last_dot_error=float(rounding),
                last_dot_bound=float(gamma_bound),
            )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    w = fp64.weights()
    engine = Engine()
    for fixture in json.loads((args.results / "summary.json").read_text())["failures"]:
        info = explain(args.results / (fixture + ".json"), w, engine)
        (args.out / (fixture + ".json")).write_text(json.dumps(info, indent=2, default=int) + "\n")
        print(fixture, len(info["mandatory"]), info["max_R2_vs_wide"], flush=True)
