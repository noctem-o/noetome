"""Separate propagated component, row-scale and local arithmetic effects at each failed norm."""

import json
import sys
from pathlib import Path

import numpy as np

from reference import fp64
from scripts.verify import save


def explain(prefix, a, b, state, name, idx):
    t, j = idx[0], idx[-1]
    if name == "final.rms":
        src, pos, gain = "residual.post", (t, 4), "norm.weight"
    elif name == "attention.rms.output":
        src, pos, gain = "residual.pre", (t, idx[1]), f"layers.{idx[1]}.attention_norm.weight"
    else:
        raise ValueError(name)
    u = np.array(a[src][pos], float)
    v = b[src][pos]
    weight = state[gain]
    ru, rv = [np.sqrt(np.mean(x * x) + 1e-5) for x in (u, v)]
    expected = weight[j] * u[j] / ru
    reference = weight[j] * v[j] / rv
    measured = float(a[name][idx])
    component = weight[j] * (u[j] - v[j]) / rv
    scale = weight[j] * u[j] * (1.0 / ru - 1.0 / rv)
    local = measured - expected
    if (
        abs(reference - b[name][idx]) > 1.0e-13
        or abs(component + scale + local - (measured - reference)) > 1.0e-13
    ):
        raise ValueError("decomposition did not close")
    return dict(
        fixture=prefix,
        site=name,
        index=idx,
        gain=float(weight[j]),
        gain_rank=1 + int((abs(weight) > abs(weight[j])).sum()),
        gain_median=float(np.median(abs(weight))),
        input_difference=float(u[j] - v[j]),
        input_term=float(component),
        row_scale_term=float(scale),
        local_norm_rounding=float(local),
        net_error=float(measured - reference),
    )


def main(suite, phase, output):
    state = fp64.weights()
    cases = []
    source = "replication-511-1"
    folder = suite / "replication"
    d = json.loads((folder / (source + ".json")).read_text())
    for site in d["failures"]:
        cases.append(
            (
                source,
                folder / (source + "-strict.npz"),
                folder / (source + "-fp64.npz"),
                site,
                d["sites"][site]["first_breach"]["index"],
            )
        )
    for key in json.loads((phase / "summary.json").read_text())["strict"]["failed"]:
        record = json.loads((phase / f"case-{key}.json").read_text())
        for site, stats in record["results"]["strict"].items():
            for failure in stats["breaches"]:
                cases.append(
                    (
                        "phase-control-" + key,
                        phase / f"strict-{key}.npz",
                        phase / f"fp64-{key}.npz",
                        site,
                        failure["index"],
                    )
                )
    rows = []
    for fixture, a_path, b_path, name, idx in cases:
        with np.load(a_path, allow_pickle=False) as a, np.load(b_path, allow_pickle=False) as b:
            rows.append(explain(fixture, a, b, state, name, tuple(idx)))
    if output.exists():
        raise FileExistsError(output)
    save(output, rows)
    for r in rows:
        print(
            r["fixture"],
            r["index"],
            r["gain_rank"],
            r["input_term"],
            r["row_scale_term"],
            r["local_norm_rounding"],
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
