"""Additional discrimination only. Never change the accepted profile or gate."""

import ctypes as c
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from noetome.compare import evaluate, first_difference
from noetome.engine import Engine
from noetome.model import sha
from noetome.trace import numerical_digest
from reference import fp64
from scripts.suite import SPLITS
from scripts.verify import save, summary


def variant(name):
    engine = Engine()
    path = Path("build") / (name + ".so")
    other = c.CDLL(str(path))
    for fn in ("nt_run", "nt_phase"):
        getattr(other, fn).argtypes = getattr(engine.lib, fn).argtypes
        getattr(other, fn).restype = getattr(engine.lib, fn).restype
    engine.profile = name
    engine.lib = other
    engine.binary = path
    engine.binary_hash = sha(path.read_bytes())
    return engine


def disassembly(library, out):
    listing = subprocess.check_output(
        ["objdump", "-d", "-Mintel", "--no-show-raw-insn", library], text=True
    )
    out.write_text(listing)
    ops = re.findall(r"^\s*[0-9a-f]+:\s+(\w+)", listing, re.M)
    prohibited = sorted(
        {s for s in ops if re.match(r"v?fn?m(add|sub)|f(ld|st|mul|div|add|sub|sqrt)", s)}
    )
    if not ops or prohibited:
        raise ValueError(f"unexpected x87 or contracted operations: {prohibited}")
    return {
        "sha256": sha(library.read_bytes()),
        "instructions_scanned": len(ops),
        "fma_or_x87_found": prohibited,
    }


def main(suite, root):
    root.mkdir(parents=True, exist_ok=False)
    strict = Engine()
    clang = variant("clang")
    phase = variant("phase64")
    scans = {
        p.name: disassembly(p, root / (p.name + ".dis"))
        for p in (strict.binary, phase.binary, clang.binary, Path("build/r1"), Path("build/r1-trace"))
    }
    save(root / "builds.json", scans)
    ph = {engine.profile: engine.phases() for engine in (strict, phase, clang)}
    np.savez(root / "phase-fixture.npz", **ph)
    changed = np.argwhere(ph["strict"].view("u4") != ph["phase64"].view("u4"))
    if not np.array_equal(ph["strict"].view("u4"), ph["clang"].view("u4")):
        raise ValueError("phase fixtures differ by compiler")
    weights = fp64.weights()
    reports = []
    clang_diff = []
    for split in SPLITS:
        cases = json.loads((suite / split / "inputs.json").read_text())
        for name, ids in cases.items():
            report = json.loads((suite / split / (name + ".json")).read_text())
            a, meta = clang.run(ids, "full")
            if (
                numerical_digest(a) != report["numerical_sha256"]["R3"]
                or meta["order"] != report["strict"]["order"]
            ):
                clang_diff.append(name)
            b = fp64.evaluate(weights, ids)
            x, _ = phase.run(ids, "full")
            result = evaluate(x, b, split == "pilots")
            result.update(
                ids=ids,
                fixture=name,
                checks={},
                first_bit_mismatch=first_difference(x, a),
                compared_against="Clang strict",
                clang_sha256=numerical_digest(a),
                experimental_phase_sha256=numerical_digest(x),
            )
            if report["failures"]:
                changes = []
                for site in report["failures"]:
                    idx = tuple(report["sites"][site]["first_breach"]["index"])
                    changes.append(
                        {
                            "site": site,
                            "index": idx,
                            "strict": float(a[site][idx]),
                            "phase64": float(x[site][idx]),
                            "R2": float(b[site][idx]),
                        }
                    )
                result["failed_entry_probe"] = changes
            save(root / (name + ".json"), result)
            reports.append(result)
        print("finished", split, "compiler differences", clang_diff, flush=True)
    s = summary(reports)
    # These diagnostics never ran a new full causality, determinism or R1 suite.
    for key in ["status", "causality", "bit_mismatches"]:
        del s[key]
    s.update(
        clang_strict_mismatches=clang_diff,
        first_phase_change=changed[0].tolist(),
        phase_entries_changed=len(changed),
        phase_total=int(ph["strict"].size),
    )
    save(root / "summary.json", s)
    print("unaccepted phase variant", s["failures"], s["max"]["logits"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
