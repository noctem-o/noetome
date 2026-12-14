"""Full recomputation acceptance and fault observations. No branch reuse here."""

import sys
from pathlib import Path

import numpy as np

from noetome.compare import evaluate, first_difference
from noetome.engine import Engine
from noetome.experiment import check_edit, donor_value, prepare
from noetome.model import sha
from noetome.trace import numerical_digest
from reference import fp64
from scripts.verify import PILOTS, save


def run_branch(engine, w, ids, baseline, spec):
    pos, level = spec["position"], spec["layer"]
    op, site = spec["operation"], spec["site"]
    edit, donor = prepare(engine, ids, spec, len(ids) - 1)
    a, info = engine.run(ids, "full", edit)
    before, after = check_edit(edit, donor)
    idx = (pos, level) if edit.unit < 0 else (pos, level, edit.unit)
    x = baseline[site][idx]

    def transform(v):
        if op == "zero":
            return np.zeros_like(v)
        if op == "scale":
            return v * np.float32(spec["factor"])
        if op == "add":
            return v + np.asarray(spec["vector"], dtype="f")
        if op == "replace":
            return np.frombuffer(donor, "<f4")
        raise ValueError(op)

    def intervention(s, layer, tensor):
        if s == site and layer == level:
            target = tensor[pos] if edit.unit < 0 else tensor[pos, edit.unit]
            target[:] = transform(target)

    b = fp64.evaluate(w, ids, intervention)
    result = evaluate(a, b, True)
    first = first_difference(a, baseline)
    checks = {
        "before": x.tobytes() == before,
        "after": transform(x).tobytes() == after == a[site][idx].tobytes(),
        "prefix": all(v[:pos].tobytes() == baseline[k][:pos].tobytes() for k, v in a.items()),
        "first_site": first is not None
        and first["site"] == site
        and first["index"][: len(idx)] == list(idx),
    }
    if site == "attention.v":
        # Both consuming heads only, no effect on this layer's scores and probabilities.
        changed = np.any(
            a["attention.mix.before_O"][:, level] != baseline["attention.mix.before_O"][:, level],
            axis=(0, 2),
        )
        checks["GQA"] = np.flatnonzero(changed).tolist() == [2 * edit.unit, 2 * edit.unit + 1]
        for k in ("attention.scores", "attention.probabilities"):
            checks[k] = a[k][:, level].tobytes() == baseline[k][:, level].tobytes()
    result["failures"].extend(k for k, v in checks.items() if not v)
    result.update(
        edit=spec,
        before=sha(before),
        after=sha(after),
        checks=checks,
        strict=info,
        first_change=first,
        numerical_sha256=numerical_digest(a),
    )
    return result


def faults(root, engine, ids, base):
    cases = {}
    mutant = Engine(profile="test")
    for number, (name, wanted) in enumerate(
        (
            ("GQA", "attention.scores"),
            ("RoPE", "attention.q.rotated"),
            ("skip", "residual.attention"),
            ("gate", "ffn.w1"),
        ),
        1,
    ):
        bad, info = mutant.run(ids, "full", fault=number)
        first = first_difference(bad, base)
        if first is None or first["site"] != wanted:
            raise ValueError(name)
        cases[name] = {"expected": wanted, "first": first, "binary": mutant.binary_hash}
    spec = {"site": "attention.v", "position": 4, "layer": 0, "group": 3, "operation": "replace"}
    spec["donor"], raw = donor_value(engine, spec, ids, 0)
    edit, immutable = prepare(engine, ids, spec, len(ids) - 1)
    engine.run(ids, edit=edit)
    check_edit(edit, immutable)
    alias = memoryview(edit.after).cast("B")[: len(raw)]
    try:
        from unittest.mock import patch

        with patch("noetome.experiment.donor_value", return_value=(spec["donor"], alias)):
            prepare(engine, ids, spec, len(ids) - 1)
    except ValueError as e:
        cases["alias"] = {
            "first": "donor snapshot",
            "error": str(e),
            "same_bytes": bytes(alias) == raw,
        }
    else:
        raise ValueError("alias undetected")
    save(root / "faults.json", cases)


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    engine = Engine()
    w = fp64.weights()
    results = []
    for prompt in (0, 3, 6):
        ids = PILOTS[prompt]
        baseline, _ = engine.run(ids, "full")
        old = numerical_digest(baseline)
        if prompt == 3:
            faults(root, engine, ids, baseline)
        for site, axis, unit in (
            ("residual.pre", None, None),
            ("attention.mix.before_O", "head", 7),
            ("attention.v", "group", 0),
            ("attention.v", "group", 3),
        ):
            for op in ("replace", "zero", "add", "scale"):
                level = {0: 0, 3: 2, 6: 4}[prompt]
                spec = dict(site=site, layer=level, position=len(ids) // 2, operation=op)
                if axis:
                    spec[axis] = unit
                if op == "replace":
                    spec["donor"], _ = donor_value(engine, spec, PILOTS[(prompt + 1) % 8], 1)
                if op == "add":
                    spec["vector"] = [((j % 5) - 2) * 0.03125 for j in range(8 if axis else 64)]
                if op == "scale":
                    spec["factor"] = -0.25
                result = run_branch(engine, w, ids, baseline, spec)
                result["fixture"] = f"pilot-{prompt}"
                save(root / f"branch-{len(results):02d}.json", result)
                results.append(result)
        if numerical_digest(baseline) != old or numerical_digest(engine.run(ids, "full")[0]) != old:
            raise ValueError("baseline changed")
    summary = {
        "branches": len(results),
        "controls": 5,
        "failures": {i: r["failures"] for i, r in enumerate(results) if r["failures"]},
        "alarms": {i: r["alarms"] for i, r in enumerate(results) if r["alarms"]},
        "max_logits": max(r["sites"]["logits"]["max"] for r in results),
        "max_probability": max(r["sites"]["attention.probabilities"]["max"] for r in results),
    }
    summary["status"] = "FAIL" if summary["failures"] else "PASS"
    save(root / "summary.json", summary)
    print(summary)
    return int(bool(summary["failures"]))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
