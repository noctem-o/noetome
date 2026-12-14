"""Prefix checks and conditional phase substitutions on fixed unedited cases."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrology.recheck import digest, inventory, read, require
from metrology.run import engines_and_weights, identity, publish
from metrology.workload import LENGTHS
from reference import fp64, r1


def rms(x):
    return float(np.mean(x.astype(float) ** 2) ** 0.5)


def phases(engine):
    table = engine.phases().astype(float)
    return table[..., 0] + 1j * table[..., 1]


def diagnose(root, out):
    out.mkdir(exist_ok=False, parents=True)
    m, idx = inventory(root)
    engines, w = engines_and_weights()
    if m["format"] == "noetome.panel.v2":
        require(identity(engines) == m["identity"], "numerical environment")
    pairs = {k: phases(engines[k]) for k in ("strict", "phase64")}
    rows = []
    prefix = defaultdict(list)
    checked = 0
    for case in m["cases"]:
        key = case["key"]
        ids = case["tokens"]
        a = root / key / "base"
        require(digest(a / "record.json") == idx["branches"][key + "/base"]["sha256"], key)
        require(digest(a / "raw.npz") == read(a / "record.json")["raw_sha256"], key)
        with np.load(a / "raw.npz", allow_pickle=False) as z:
            logits = {p: z[p + "/logits"] for p in (*engines, "r2")}
        n = len(ids)
        if case.get("family", "").startswith("prefix"):
            for cut in LENGTHS:
                if case["family"] == "prefix-00":
                    for p, e in engines.items():
                        require(
                            e.run(ids[:cut])[0]["logits"].tobytes() == logits[p][:cut].tobytes(),
                            (key, p, cut),
                        )
                    require(
                        r1.run(ids[:cut], False)[0]["logits"].tobytes()
                        == logits["strict"][:cut].tobytes(),
                        (key, "r1", cut),
                    )
                    checked += 1
                prefix[case["arm"]].append(
                    [
                        cut,
                        rms(logits["strict"][:cut] - logits["r2"][:cut]),
                        rms(logits["phase64"][:cut] - logits["r2"][:cut]),
                    ]
                )
        # Each substitution uses identical named FP64 weights, reductions and IDs.
        y = {
            k: fp64.evaluate(w, ids, phase_override=table[:n])["logits"]
            for k, table in pairs.items()
        }
        observed = logits["phase64"].astype(float) - logits["strict"]
        predicted = y["phase64"] - y["strict"]
        row = dict(
            key=key,
            arm=case["arm"],
            length=n,
            observed_rms=rms(observed),
            conditional_rms=rms(predicted),
            residual_rms=rms(observed - predicted),
        )
        for p in pairs:
            row[p + "_phase_alone"] = rms(y[p] - logits["r2"])
            row[p + "_matched"] = rms(logits[p] - y[p])
        if not np.isfinite(list(row.values())[2:]).all():
            raise ValueError("nonfinite phase diagnostic")
        rows.append(row)
    require(checked == 24 and len(rows) == len(m["cases"]), "prefix coverage")
    summary = {}
    for arm, values in prefix.items():
        summary[arm] = [
            [cut, *np.median([v[1:] for v in values if v[0] == cut], axis=0).tolist()]
            for cut in LENGTHS
        ]
    with (out / "phase.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    medians = {
        arm: {
            k: float(np.median([row[k] for row in rows if row["arm"] == arm]))
            for k in list(rows[0])[3:]
        }
        for arm in sorted({row["arm"] for row in rows})
    }
    publish(
        out / "diagnostics.json",
        dict(
            prefix_checks=checked, prefix=summary, medians=medians, manifest=idx["manifest_sha256"]
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    diagnose(args.root, args.out)
