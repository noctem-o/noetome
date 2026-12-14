"""Fresh paired phase diagnostic. See docs/PHASE-CONTROL.md."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.profiles import variant
from noetome.compare import RESIDUAL, allowances, first_difference
from noetome.engine import Engine
from noetome.trace import SITES, numerical_digest
from reference import fp64, r1
from scripts.verify import save


def outcome(a, b):
    values = {}
    for i in sorted(RESIDUAL | {21}):
        key = SITES[i]
        error = a[key] - b[key]
        diff = abs(error)
        limit = allowances(b[key], i)
        breaches = []
        for idx in np.argwhere(diff > limit):
            point = tuple(idx)
            breaches.append(
                dict(
                    index=idx.tolist(),
                    candidate=float(a[key][point]),
                    reference=float(b[key][point]),
                    limit=float(limit[point]),
                )
            )
        if not np.isfinite(error).all():
            raise ArithmeticError(key)
        values[key] = dict(
            max=float(diff.max()), rms=float(np.sqrt(np.mean(error**2))), breaches=breaches
        )
    return values


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    ids = np.random.Generator(np.random.PCG64(260032003)).integers(0, 512, (16, 512)).tolist()
    save(root / "inputs.json", ids)
    engine = Engine()
    changed = variant("phase64")
    w = fp64.weights()
    xy = engine.phases().astype(float)
    phases = xy[:, :, 0] + 1j * xy[:, :, 1]
    reports = []
    for i, seq in enumerate(ids):
        a, meta = engine.run(seq, "full")
        up, raw = r1.run(seq)
        first = first_difference(a, up)
        if first or meta["order"] != raw["order"]:
            raise ValueError(first)
        del up
        b = fp64.evaluate(w, seq)
        exp, _ = changed.run(seq, "full")
        ref = fp64.evaluate(w, seq, phase_override=phases)
        results = {
            "strict": outcome(a, b),
            "alternate": outcome(exp, b),
            "strict_on_matched_phase": outcome(a, ref),
            "phase_only": outcome(ref, b),
        }
        record = dict(
            index=i,
            r1_strict_equal=True,
            order=meta["order"],
            digests=[numerical_digest(x) for x in (a, b, exp, ref)],
            results=results,
        )
        if any(r["breaches"] for r in results["strict"].values()):
            np.savez(root / f"strict-{i}.npz", **a)
            np.savez(root / f"fp64-{i}.npz", **b)
        save(root / f"case-{i}.json", record)
        reports.append(results)
        print(
            i, results["strict"]["logits"]["rms"], results["alternate"]["logits"]["rms"], flush=True
        )
        del a, b, exp, ref
    s = {}
    for profile in reports[0]:
        rows = [x[profile] for x in reports]
        s[profile] = dict(
            median_rms=float(np.median([r["logits"]["rms"] for r in rows])),
            max_logit_error=max(r["logits"]["max"] for r in rows),
            failed={
                i: {key: len(v["breaches"]) for key, v in r.items() if v["breaches"]}
                for i, r in enumerate(rows)
                if any(z["breaches"] for z in r.values())
            },
        )
    wins = sum(r["alternate"]["logits"]["rms"] < r["strict"]["logits"]["rms"] for r in reports)
    s.update(
        wins=wins,
        cases=len(reports),
        directional_prediction="PASS" if wins >= 12 else "FAIL",
        strict_binary=engine.binary_hash,
        alternate_binary=changed.binary_hash,
    )
    save(root / "summary.json", s)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
