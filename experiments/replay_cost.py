"""Paired timings of successful audited branches. No path to an unchecked replay result."""

import json
import random
import statistics
import sys
import time
from pathlib import Path

from experiments.replay import Session, VALUE
from noetome.experiment import peak_kib
from noetome.model import sha
from scripts.verify import fixtures, save

CLOCK = time.perf_counter_ns


class Timer:
    """Observe the two existing private calls without changing arguments or comparison."""

    def __init__(self, function):
        self.function = function
        self.times = []

    def __call__(self, *args):
        start = CLOCK()
        result = self.function(*args)
        self.times.append(CLOCK() - start)
        return result


def main(root):
    root.mkdir(exist_ok=False, parents=True)
    seed = 260032009
    rng = random.Random(seed)
    summary = {"shuffle_seed": seed, "samples_per_case": 7, "warmups": 1, "cases": {}}
    for split, name in (("pilots", "pilot-3"), ("boundary", "boundary-512-0")):
        ids = fixtures(split)[name]
        start = CLOCK()
        session = Session(ids)
        setup = CLOCK() - start
        full = Timer(session.engine.lib.nt_run)
        suffix = Timer(session.lib.nt_suffix)
        session.engine.lib.nt_run = full
        session.lib.nt_suffix = suffix
        rows = []
        expected = {}
        baseline = sha(session._snapshot[-len(ids) * 512 * 4 :])
        schedule = [
            (layer, p, factor)
            for layer in (0, 4)
            for p in (1, len(ids) // 2, len(ids) - 1)
            for factor in (0.0, 1.0)
        ]
        for trial in range(-1, 7):
            rng.shuffle(schedule)
            for layer, p, factor in schedule:
                key = f"layer{layer}-pos{p}-scale{int(factor)}"
                edit = dict(
                    site=VALUE, layer=layer, position=p, group=3, operation="scale", factor=factor
                )
                start = CLOCK()
                record = session.audited(ids, edit)
                elapsed = CLOCK() - start
                if len(full.times) != 1 or len(suffix.times) != 1:
                    raise ValueError("one full and one suffix per request required")
                if expected.setdefault(key, record) != record or (
                    factor == 1.0 and record["logits"] != baseline
                ):
                    raise ValueError("non-repeatable or changed no-op")
                f, s = full.times.pop(), suffix.times.pop()
                rows.append(
                    dict(
                        key=key,
                        round=trial,
                        request=edit,
                        logits=record["logits"],
                        full_ns=f,
                        suffix_ns=s,
                        both_and_checks_ns=elapsed,
                        host_ns=elapsed - f - s,
                    )
                )
        save(
            root / (name + ".json"),
            dict(tokens=ids, parent=session.digest(), baseline=baseline, rows=rows),
        )
        medians = {}
        for key in sorted(expected):
            selected = [r for r in rows if r["round"] >= 0 and r["key"] == key]
            medians[key] = {
                field: statistics.median(r[field] for r in selected)
                for field in ("full_ns", "suffix_ns", "both_and_checks_ns", "host_ns")
            }
        summary["cases"][name] = dict(
            setup_ns=setup,
            stored_parent_bytes=len(session._snapshot),
            process_peak_kib=peak_kib(),
            checked=len(rows),
            median=medians,
        )
    save(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
