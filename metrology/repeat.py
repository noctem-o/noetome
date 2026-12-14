"""Fresh-process numerical repeat. Sequential by design, no process pool."""

import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

from metrology.edits import reference
from metrology.recheck import digest, inputs, inventory, read, require
from metrology.run import engines_and_weights, identity, publish, stamp
from noetome.engine import Engine
from noetome.experiment import check_edit, donor_value, prepare
from noetome.trace import numerical_digest
from reference import fp64, r1


def sample(root, out, all_paths):
    manifest, index = inventory(root)
    if all_paths:
        engines, w = engines_and_weights()
        require(identity(engines) == manifest["identity"], "rerun environment")
    else:
        engines = {"strict": Engine()}
    require(
        engines["strict"].binary_hash == manifest["identity"]["build"]["strict"]["sha256"],
        "strict binary",
    )
    rows = {}
    for case in manifest["cases"]:
        ids = case["tokens"]
        for label, branch in inputs(case):
            record = read(root / label / "record.json")
            require(
                digest(root / label / "record.json") == index["branches"][label]["sha256"], label
            )
            spec = branch["spec"]
            try:
                hashes = {}
                for name, engine in engines.items():
                    edit = donor = None
                    if spec:
                        request = spec.copy()
                        if spec["operation"] == "replace":
                            src = spec["donor"]
                            request["donor"], _ = donor_value(
                                engine, spec, src["tokens"], src["position"]
                            )
                        edit, donor = prepare(engine, ids, request, len(ids) - 1)
                    forward, info = engine.run(ids, "full", edit)
                    if edit:
                        check_edit(edit, donor)
                    hashes[name] = numerical_digest(forward)
                    expected = record["execution"][name]
                    require(
                        info["order"] == (expected["info"] if spec else expected[0])["order"], label
                    )
                    if name == "fp64":
                        candidate = forward
                    del forward
                if all_paths:
                    double = reference(w, ids, spec) if spec else fp64.evaluate(w, ids)
                    hashes["r2"] = numerical_digest(double)
                    require(set(double) == set(candidate), label)
                    for key, v in double.items():
                        # Independent Boolean gate using the whole trace. Zero tails are required.
                        d = np.abs(v - candidate[key])
                        bound = manifest["identity"]["controls"]["limits"][key]
                        count = int((d > bound).sum())
                        require(count == record["results"]["fp64_r2"]["sites"][key]["over"], key)
                    del double, candidate
                    if not spec:
                        hashes["r1"] = numerical_digest(r1.run(ids)[0])
                mismatch = [
                    k
                    for k, h in hashes.items()
                    if h != record["digests"]["strict" if k == "r1" else k]
                ]
                rows[label] = dict(digests=hashes, mismatch=mismatch)
            except Exception:
                rows[label] = dict(error=traceback.format_exc(), mismatch=["exception"])
    payload = dict(
        pid=os.getpid(),
        affinity=sorted(os.sched_getaffinity(0)),
        utc=stamp(),
        all_paths=all_paths,
        rows=rows,
        manifest_sha256=index["manifest_sha256"],
        binary=engines["strict"].binary_hash,
    )
    publish(out, payload)


def repeat(root, out):
    out.mkdir(exist_ok=False, parents=True)
    _, index = inventory(root)
    failures = []
    pids = []
    totals = {}
    for i in range(10):
        file = out / f"{i:02d}.json"
        cmd = [sys.executable, "-m", "metrology.repeat", str(root), str(file), "--sample", str(i)]
        try:
            subprocess.run(cmd, check=True, timeout=1800)
            r = read(file)
            require(
                r["manifest_sha256"] == index["manifest_sha256"] and r["all_paths"] == (i == 0),
                "sample",
            )
            require(set(r["rows"]) == set(index["branches"]), "missing branches")
            for key, entry in r["rows"].items():
                if entry["mismatch"]:
                    failures.append([i, key, entry["mismatch"]])
                for name in entry.get("digests", {}):
                    totals[name] = totals.get(name, 0) + 1
            pids.append(r["pid"])
        except Exception:
            failures.append([i, "child", traceback.format_exc()])
        print(stamp(), i, totals, len(failures), flush=True)
    ok = not failures and len(set(pids)) == 10
    publish(
        out / "summary.json",
        dict(
            status="PASS" if ok else "FAIL",
            pids=pids,
            mismatches=failures,
            totals=totals,
            manifest_sha256=index["manifest_sha256"],
        ),
    )
    return int(not ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sample", type=int)
    args = p.parse_args()
    if args.sample is None:
        raise SystemExit(repeat(args.root, args.out))
    sample(args.root, args.out, args.sample == 0)
