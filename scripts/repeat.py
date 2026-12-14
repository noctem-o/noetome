"""Ten fresh processes, each loading anew and hashing all numerical tensor bytes."""

import json
import os
import subprocess
import sys
from pathlib import Path

from noetome.engine import Engine
from noetome.trace import numerical_digest
from reference import fp64, r1
from scripts.verify import save


def sample(splits):
    engine = Engine()
    w = fp64.weights()
    records = {}
    for root in splits:
        cases = json.loads((root / "inputs.json").read_text())
        for key, ids in cases.items():
            strict, si = engine.run(ids, "full")
            upstream, ui = r1.run(ids)
            double = fp64.evaluate(w, ids)
            if si["order"] != ui["order"]:
                raise ValueError("event order")
            records[key] = {
                "R1": numerical_digest(upstream),
                "R2": numerical_digest(double),
                "R3": numerical_digest(strict),
            }
    return {"pid": os.getpid(), "binary": engine.binary_hash, "digests": records}


def verify(root, splits):
    root.mkdir(parents=True, exist_ok=False)
    expected = {}
    for split in splits:
        for key in json.loads((split / "inputs.json").read_text()):
            if key in expected:
                raise ValueError("duplicate fixture")
            expected[key] = json.loads((split / (key + ".json")).read_text())["numerical_sha256"]
    pids = []
    errors = []
    for k in range(10):
        proc = subprocess.run([sys.executable, __file__, "--sample", *splits], capture_output=True)
        if proc.returncode:
            (root / f"failed-{k}.log").write_bytes(proc.stderr)
            proc.check_returncode()
        record = json.loads(proc.stdout)
        save(root / f"process-{k}.json", record)
        pids.append(record["pid"])
        for key, h in expected.items():
            if h != record["digests"].get(key):
                errors.append([k, key])
        print("fresh process", k + 1, "cases", len(expected), "mismatches", len(errors), flush=True)
    ok = len(set(pids)) == 10 and not errors
    save(
        root / "summary.json",
        dict(
            status="PASS" if ok else "FAIL",
            pids=pids,
            cases=len(expected),
            mismatch=errors,
            trajectories=10 * len(expected) * 3,
        ),
    )
    return not ok


if __name__ == "__main__":
    args = list(map(Path, sys.argv[2:]))
    if sys.argv[1] == "--sample":
        print(json.dumps(sample(args)))
    else:
        sys.exit(int(verify(Path(sys.argv[1]), args)))
