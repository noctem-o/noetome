"""CPU measurements, checked logits. Run only after the numerical comparisons."""

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from noetome.engine import Engine
from noetome.experiment import prepare
from noetome.model import sha
from reference import fp64, r1
from scripts.verify import PILOTS, fixtures, save


def distribution(values):
    return dict(
        zip(
            ("min", "p25", "median", "p75", "max"),
            map(float, np.quantile(values, [0, 0.25, 0.5, 0.75, 1.0])),
        )
    )


def core(engine, ids, edited):
    n = len(ids)
    raw = engine.model.flat.tobytes() + np.array(ids, dtype="<i4").tobytes()
    expected = engine.run(ids)[0]["logits"].tobytes()
    other = engine.run(ids, edit=prepare(engine, ids, edited, n - 1)[0])[0]["logits"].tobytes()
    results = {}
    for mode, name in enumerate(("strict", "flushed", "scale", "select", "full")):
        p = subprocess.run(
            ["build/bench", str(n), str(mode)], input=raw, capture_output=True, check=True
        )
        if p.stdout != (other if mode == 2 else expected) * 13:
            raise ValueError("benchmark changed logits")
        rows = [json.loads(line) for line in p.stderr.splitlines()]
        timed = rows[2:]
        counters = {}
        for i, event in enumerate(("cycles", "instructions", "cache_references", "cache_misses")):
            readings = [r["events"][i] for r in timed]
            if all(run > 0 and enabled == run and err == 0 for val, enabled, run, err in readings):
                counters[event] = statistics.median(v[0] for v in readings)
            else:
                counters[event] = None
        results[name] = {
            "rows": rows,
            "ns": distribution([r["ns"] for r in timed]),
            "median_counters": counters,
            "event_bytes": timed[0]["event_bytes"],
            "peak_kib": max(r["peak_kib"] for r in rows),
        }
    return results


def publication(root, ids, edit):
    n = len(ids)
    choices = {
        "plain": {"trace": "none"},
        "full": {"trace": "full"},
        "edited": {
            "edit": edit,
            "trace": {"sites": [edit["site"]], "position": n - 1, "layer": 0, "head": 3},
        },
    }
    result = {}
    save(root / "tokens.json", ids)
    for key, request in choices.items():
        request["readout"] = {"position": n - 1, "logit_ids": [346, 385]}
        save(root / (key + ".json"), request)
        out = root / key
        t = time.perf_counter_ns()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "noetome",
                "--tokens",
                root / "tokens.json",
                "--request",
                root / (key + ".json"),
                "--out",
                out,
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        total = time.perf_counter_ns() - t
        meta = json.loads((out / "manifest.json").read_text())
        result[key] = {
            "wall_ns": total,
            "process_peak_kib": meta["process_peak_kib"],
            "tensor_bytes": sum(p.stat().st_size for p in out.glob("*.f32")),
            "index_bytes": (out / "manifest.json").stat().st_size,
            "core_ns": meta["execution"]["core_ns"],
        }
    return result


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    engine = Engine()
    info = {
        "affinity": sorted(os.sched_getaffinity(0)),
        "binary": engine.binary_hash,
        "benchmark_binary": sha(Path("build/bench").read_bytes()),
        "cases": {},
    }
    runs = {"pilot-3": PILOTS[3], "boundary-512-0": fixtures("boundary")["boundary-512-0"]}
    for name, ids in runs.items():
        folder = root / name
        folder.mkdir()
        site = dict(
            site="attention.mix.before_O",
            layer=0,
            position=len(ids) - 1,
            head=3,
            operation="scale",
            factor=0.0,
        )
        rows = core(engine, ids, site)
        save(folder / "core.json", rows)
        summary = {
            key: {k: v for k, v in values.items() if k != "rows"} for key, values in rows.items()
        }
        reference = {}
        for trace in [False, True]:
            timing = []
            for i in range(7):
                arrays, cost = r1.run(ids, trace)
                timing.append(cost)
                if arrays["logits"].tobytes() != engine.run(ids)[0]["logits"].tobytes():
                    raise ValueError("R1 disagreement")
                del arrays
            save(folder / f"r1-{trace}.json", timing)
            reference["observed" if trace else "plain"] = distribution(
                [v["wall_s"] * 1.0e9 for v in timing]
            )
        summary["R1_ns"] = reference
        summary["cli"] = publication(folder, ids, site)
        info["cases"][name] = summary
        print(
            name,
            "strict ns",
            summary["strict"]["ns"],
            "counters",
            summary["strict"]["median_counters"],
            flush=True,
        )
    w = fp64.weights()
    for name, ids in runs.items():
        values = []
        for i in range(7):
            t = time.perf_counter_ns()
            cuts = fp64.evaluate(w, ids)
            values.append(time.perf_counter_ns() - t)
            del cuts
        save(root / name / "fp64_ns.json", values)
        info["cases"][name]["R2_ns"] = distribution(values)
    save(root / "summary.json", info)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
