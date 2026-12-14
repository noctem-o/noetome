"""Three-way, all-entry checks. No thresholds are fitted here."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from noetome.compare import evaluate, first_difference
from noetome.engine import Engine
from noetome.trace import SITES, numerical_digest
from reference import fp64, r1

LENGTHS = (1, 2, 8, 31, 127, 255, 511, 512)
PILOTS = json.loads(Path("tests/fixtures/pilots.json").read_text())


def fixtures(split):
    if split == "pilots":
        return {f"pilot-{i}": ids for i, ids in enumerate(PILOTS)}
    rng = np.random.Generator(
        np.random.PCG64(
            {"boundary": 260032000, "confirmation": 260032001, "replication": 260032002}[split]
        )
    )
    cases = {"bos": [1]} if split == "boundary" else {}
    for n in LENGTHS:
        if split == "boundary":
            cases[f"alternate-{n}"] = [511 * (i % 2) for i in range(n)]
            cases[f"repeat-{n}"] = [511] * n
        for i in range(1 if split == "boundary" else 4):
            cases[f"{split}-{n}-{i}"] = rng.integers(0, 512, n).tolist()
    return cases


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check(engine, w, ids, pilot, root, key):
    a, info = engine.run(ids, "full")
    bare, _ = engine.run(ids)
    ref, r1stats = r1.run(ids)
    plain, r1bare = r1.run(ids, False)
    double = fp64.evaluate(w, ids)
    diff = first_difference(a, ref)
    report = evaluate(a, double, pilot)
    reference_ranks = np.argsort(-double["logits"], axis=1, kind="stable")
    strict_ranks = np.argsort(-a["logits"], axis=1, kind="stable")
    t, r = np.nonzero(reference_ranks != strict_ranks)
    np.savez_compressed(
        root / (key + "-rank-changes.npz"),
        positions=t.astype("u2"),
        ranks=r.astype("u2"),
        R2=reference_ranks[t, r].astype("u2"),
        R3=strict_ranks[t, r].astype("u2"),
    )
    if len(t) != report["decisions"]["changed_rank_positions"]:
        raise ValueError("rank accounting mismatch")
    report["first_rounded_R2_difference"] = first_difference(
        a, {k: x.astype("<f4") for k, x in double.items()}
    )
    control = {
        "r1": plain["logits"].tobytes() == ref["logits"].tobytes(),
        "r3": bare["logits"].tobytes() == a["logits"].tobytes(),
        "order": info["order"] == r1stats["order"],
        "r1_r3": diff is None,
    }
    if len(ids) > 1:
        cut = max(1, len(ids) // 2)
        future = ids[:cut] + [(i + 227) % 512 for i in ids[cut:]]
        alternative, _ = engine.run(future, "full")
        control["causal"] = all(
            x[:cut].tobytes() == alternative[k][:cut].tobytes() for k, x in a.items()
        )
        control["future_changed"] = (
            a["embedding"][cut:].tobytes() != alternative["embedding"][cut:].tobytes()
        )
    else:
        cut = None
    digests = {"R1": numerical_digest(ref), "R2": numerical_digest(double), "R3": numerical_digest(a)}
    if report["alarms"]:
        # Replay upstream from original IDs so all intervening parents and the
        # triggered operation itself are compared under identical scalar semantics.
        rerun, _ = r1.run(ids)
        control["same_input_replay"] = first_difference(a, rerun) is None
    report["failures"].extend(k for k, v in control.items() if not v)
    report.update(
        fixture=key,
        ids=ids,
        cut=cut,
        checks=control,
        numerical_sha256=digests,
        first_bit_mismatch=diff,
        strict=info,
        upstream=r1stats,
        uninstrumented=r1bare,
    )
    if pilot or report["failures"] or diff:
        # Lossless local fixture for first-divergence investigations.
        np.savez(root / (key + "-strict.npz"), **a)
        np.savez(root / (key + "-fp64.npz"), **double)
        if diff:
            np.savez(root / (key + "-r1.npz"), **ref)
    save(root / (key + ".json"), report)
    return report


def summary(reports):
    out = {
        "cases": len(reports),
        "positions": sum(len(r["ids"]) for r in reports),
        "checked_values": sum(sum(s["count"] for s in r["sites"].values()) for r in reports),
        "failures": {r["fixture"]: r["failures"] for r in reports if r["failures"]},
        "alarms": {r["fixture"]: r["alarms"] for r in reports if r["alarms"]},
        "max": {k: max(r["sites"][k]["max"] for r in reports) for k in SITES},
        "breaches": {k: sum(r["sites"][k]["breaches"] for r in reports) for k in SITES},
        "sum_error": max(r["sites"][SITES[9]]["sum_error"] for r in reports),
        "max_tiny_log_gap": max(r["sites"][SITES[9]]["max_tiny_log_gap"] for r in reports),
        "underflows": sum(r["sites"][SITES[9]]["fp32_zeros"] for r in reports),
        "rank_positions": sum(r["decisions"]["changed_rank_positions"] for r in reports),
        "winner_changes": sum(len(r["decisions"]["changed_winners"]) for r in reports),
        "unresolved": sum(len(r["decisions"]["unresolved"]) for r in reports),
        "bit_mismatches": sum(r["first_bit_mismatch"] is not None for r in reports),
        "causality": sum(r["checks"].get("causal", False) for r in reports),
    }
    out["status"] = "FAIL" if out["failures"] else "PASS"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["pilots", "boundary", "confirmation", "replication"])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    cases = fixtures(args.split)
    save(root / "inputs.json", cases)
    engine = Engine()
    w = fp64.weights()
    reports = []
    for key, ids in cases.items():
        t = time.monotonic()
        r = check(engine, w, ids, args.split == "pilots", root, key)
        print(
            key,
            "max logits",
            r["sites"]["logits"]["max"],
            "alarms",
            r["alarms"],
            "failures",
            r["failures"],
            "seconds",
            round(time.monotonic() - t, 3),
            flush=True,
        )
        reports.append(r)
    totals = summary(reports)
    save(root / "summary.json", totals)
    print(totals["status"])
    return int(bool(totals["failures"]))


if __name__ == "__main__":
    sys.exit(main())
