"""Reevaluate known 001B probes and cross-link the six selected MPFR coordinates."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from metrology import oracle, workload
from metrology.recheck import V1, read, require
from metrology.run import engines_and_weights, identity, publish, stamp
from noetome.trace import numerical_digest
from reference import fp64, r1


def study(a, b):
    err = a["logits"] - b["logits"]
    bad = []
    for site in sorted(V1):
        gap = np.abs(a[site] - b[site])
        limit = (5e-5 if site == "logits" else 2e-5) + 2e-5 * abs(b[site])
        for where in np.argwhere(gap > limit):
            i = tuple(where)
            bad.append(
                dict(site=site, index=where.tolist(), error=float(gap[i]), limit=float(limit[i]))
            )
    return dict(rms=float(np.mean(err**2) ** 0.5), over=bad)


def challenge(root, known, engines, w):
    probes = workload.old_inputs()[0][-48:]
    records = {}
    for name, panel in (("fresh-uniform-32", probes[:32]), ("fresh-structured-16", probes[32:])):
        ref = known[name]
        require(
            hashlib.sha256(np.asarray(panel, "<i4").tobytes()).hexdigest()
            == ref["tokens_sha256_int32le"],
            name,
        )
        counts = []
        phase = []
        lower = 0
        for i, ids in enumerate(panel):
            upstream, info = r1.run(ids)
            strict, order = engines["strict"].run(ids, "full")
            require(
                info["order"] == order["order"]
                and numerical_digest(upstream) == numerical_digest(strict),
                (name, i),
            )
            del upstream
            mixed = engines["phase64"].run(ids, "full")[0]
            target = fp64.evaluate(w, ids)
            a, b = study(strict, target), study(mixed, target)
            counts.append(len(a["over"]))
            lower += int(b["rms"] < a["rms"])
            phase.extend([dict(case_index=i, **row) for row in b["over"]])
            publish(
                root / f"{name}-{i}.json",
                dict(strict=a, phase64=b, tokens=ids, r1_r3=numerical_digest(strict)),
            )
            del strict, mixed, target
        records[name] = dict(strict=counts, phase64=phase, lower_rms=lower)
        require(
            counts == ref["strict_counts_in_order"] and lower == ref["phase64_lower_rms_wins"], name
        )
        require(len(phase) == ref["phase64_breach_total"], name)
        for actual, expected in zip(phase, ref["phase_breaches"], strict=True):
            require(
                actual["site"] == expected["site"]
                and actual["index"] == expected["index"]
                and actual["error"] == expected["abs_error"]
                and actual["limit"] == expected["limit"],
                name,
            )
        print(name, sum(counts), len(phase), lower, flush=True)
    return records


def witnesses(root, known, engines, w):
    cases = read(Path("tests/fixtures/witnesses.json"))
    out = []
    for row, historical in zip(cases, known, strict=True):
        name = row["fixture"]
        require(name == historical["fixture"], name)
        ids, site, idx = row["ids"], row["site"], tuple(row["index"])
        hi, lo, gaps, meta = oracle.evaluate(ids, [346, 385])
        now = float(hi[site][idx])
        native = engines["fp64"].run(ids, "full")[0]
        r2 = fp64.evaluate(w, ids)
        difference = abs((float(r2[site][idx]) - now) - float(lo[site][idx]))
        point = dict(
            fixture=name,
            mp200_rounded=now,
            r2_abs=difference,
            fp64_abs=abs((float(native[site][idx]) - now) - float(lo[site][idx])),
            convergence=float(gaps[site][idx]),
            worst_convergence=max(float(g.max()) for g in gaps.values()),
            whole_trace_max=max(float(abs((native[k] - hi[k]) - lo[k]).max()) for k in hi),
        )
        out.append(point)
        publish(root / f"{name}.json", dict(**point, meta=meta))
        print(name, point, flush=True)
        require(
            now == historical["mpfr_rounded64"]
            and math.isclose(
                difference, historical["abs_R2_minus_reported_mpfr"], rel_tol=0, abs_tol=1e-29
            ),
            name,
        )
        del hi, lo, gaps, native, r2
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    target = p.parse_args().out
    target.mkdir(parents=True, exist_ok=False)
    previous = read(Path("results/001c/foundation.json"))["independent_001b"]
    engines, w = engines_and_weights()
    publish(target / "profile.json", dict(identity=identity(engines), utc=stamp()))
    a = challenge(target, previous["challenges"], engines, w)
    b = witnesses(target, previous["selected_coordinates"], engines, w)
    publish(target / "historical.json", dict(author_reproduction=True, known_probes=a, witnesses=b))
