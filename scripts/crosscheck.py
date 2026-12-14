"""Reconcile two completed suites. Success means reproducible evidence, even for failed gates."""

import json
import sys
from pathlib import Path

import numpy as np

from noetome.trace import SITES, numerical_digest
from scripts.suite import SPLITS
from scripts.verify import fixtures, summary


def read(path):
    return json.loads(path.read_text())


def require(condition, key):
    if not condition:
        raise ValueError(f"inconsistent evidence at {key}")


def repeats(directory, expected, binary):
    pids = []
    for i in range(10):
        file = directory / f"process-{i}.json"
        data = read(file)
        require(data["binary"] == binary and data["digests"] == expected, file)
        pids.append(data["pid"])
    total = read(directory / "summary.json")
    require(
        len(set(pids)) == 10
        and total["status"] == "PASS"
        and pids == total.get("pids", total.get("processes")),
        directory,
    )
    return total["trajectories"]


def inspect(root):
    host = read(root / "host.json")
    binary = host["binaries"]["build/libnoetome.so"]
    reports = []
    digests = {}
    info = {}
    for split in SPLITS:
        path = root / split
        cases = fixtures(split)
        require(cases == read(path / "inputs.json"), split)
        batch = []
        for key, ids in cases.items():
            r = read(path / (key + ".json"))
            require(r["ids"] == ids and r["fixture"] == key and all(r["checks"].values()), key)
            require(not r["alarms"] or r["checks"].get("same_input_replay"), key)
            n = len(ids)
            count = sum(v["count"] for v in r["sites"].values())
            # 640 global + 5 × 1,316 per position, plus two causal triangles per head.
            require(count == 7220 * n + 40 * n * (n + 1), key)
            with np.load(path / (key + "-rank-changes.npz"), allow_pickle=False) as archive:
                changes = r["decisions"]["changed_rank_positions"]
                require(
                    all(x.size == changes for x in archive.values())
                    and np.all(archive["R2"] != archive["R3"]),
                    key,
                )
            digests[key] = r["numerical_sha256"]
            require(digests[key]["R1"] == digests[key]["R3"], key)
            if split == "pilots" or r["failures"]:
                for suffix, oracle in (("strict", "R3"), ("fp64", "R2")):
                    with np.load(path / f"{key}-{suffix}.npz", allow_pickle=False) as a:
                        require(
                            set(a.files) == set(SITES)
                            and numerical_digest(a) == digests[key][oracle],
                            key,
                        )
            batch.append(r)
        totals = summary(batch)
        require(totals == read(path / "summary.json"), path)
        info[split] = {k: v for k, v in totals.items() if k not in ("max", "alarms", "breaches")}
        info[split]["max"] = {
            k: totals["max"][k] for k in ("residual.post", "attention.probabilities", "logits")
        }
        info[split]["alarm_cases"] = len(totals["alarms"])
        reports.extend(batch)

    all_cases = summary(reports)
    require(all_cases == read(root / "comparison.json"), root)
    edits = {}
    for f in sorted((root / "edits").glob("branch-*.json")):
        x = read(f)
        require(all(x["checks"].values()) and not x["failures"], f)
        edits[f.stem] = x["numerical_sha256"]
    require(len(edits) == 48, root / "edits")
    checks = {
        "source": (root / "source.log").read_text().strip(),
        "suite_decisions": read(root / "decisions.json"),
        "profiles_checked": repeats(root / "repeat", digests, binary),
    }
    if "repeat-edits" in checks["suite_decisions"]:
        checks["edited_trajectories"] = repeats(root / "repeat-edits", edits, binary)
    result = {k: v for k, v in all_cases.items() if k != "alarms"}
    result["alarm_cases"] = len(all_cases["alarms"])
    result["tiny_positive_reference"] = sum(
        r["sites"]["attention.probabilities"]["tiny_count"] for r in reports
    )
    result["reference_sum_error"] = max(
        r["sites"]["attention.probabilities"]["reference_sum_error"] for r in reports
    )
    return checks, digests, edits, info, result


def compare(first, second):
    a, d1, e1, s1, totals = inspect(first)
    b, d2, e2, s2, other = inspect(second)
    require(d1 == d2 and e1 == e2 and s1 == s2 and totals == other, "cross-run digests and metrics")
    files = [
        "layout.json",
        "edits/summary.json",
        "replay/summary.json",
        "replay/replay.csv",
        "replay/strict-branches.json",
        "curve/curve.csv",
        "curve/response.json",
        "curve/steps.csv",
        "curve/screen.csv",
        "curve/screen.json",
    ]
    for file in files:
        require((first / file).read_bytes() == (second / file).read_bytes(), file)
    return {
        "scope": "reproducibility only",
        "identical": True,
        "runs": [a, b],
        "splits": s1,
        "all": totals,
        "edits": read(first / "edits/summary.json"),
        "replay": read(first / "replay/summary.json"),
        "response": read(first / "curve/response.json"),
        "screen": read(first / "curve/screen.json"),
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: scripts/cpu python scripts/crosscheck.py FIRST SECOND")
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
