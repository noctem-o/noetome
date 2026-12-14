"""Local portable audit handoff run. Preserve failed gates while finishing independent controls."""

import json
import subprocess
import sys
import time
from pathlib import Path

from scripts.verify import save, summary

SPLITS = ("pilots", "boundary", "confirmation", "replication")


def main(root):
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    steps = []

    def run(name, args, gate=None, json_output=False):
        print(name, flush=True)
        start = time.monotonic()
        log = root / (name + (".json" if json_output else ".log"))
        with log.open("xb") as f, (root / (name + ".stderr")).open("xb") as err:
            rc = subprocess.run(args, stdout=f, stderr=err).returncode
        steps.append(
            dict(name=name, command=list(map(str, args)), exit=rc, seconds=time.monotonic() - start)
        )
        save(root / "commands.json", steps)
        if rc:
            # A negative decision is a complete result. Do not hide crashes.
            if gate and rc == 1 and (root / gate / "summary.json").is_file():
                if json.loads((root / gate / "summary.json").read_text())["status"] == "FAIL":
                    return
            raise SystemExit(f"interrupted at {name}, inspect {log} and {name}.stderr")

    py = sys.executable
    run("source", ["git", "rev-parse", "HEAD"])
    run("tree", ["git", "status", "-sb"])
    run("fetch", [py, "scripts/fetch.py"])
    run("upstream", ["sha256sum", "-c", "reference/upstream.sha256"])
    run(
        "build",
        [
            "make",
            "-B",
            "all",
            "build/probe",
            "build/test.so",
            "build/reverse.so",
            "build/suffix.so",
            "build/bench",
        ],
    )
    run("layout", [py, "scripts/audit.py"], json_output=True)
    run("host", [py, "scripts/environment.py"], json_output=True)
    run("unit", ["make", "-s", "test"])
    run("sanitize", ["make", "sanitize", "sanitize-suffix"])
    all_cases = []
    for split in SPLITS:
        run(split, [py, "scripts/verify.py", split, root / split], split)
        inputs = json.loads((root / split / "inputs.json").read_text())
        all_cases.extend(json.loads((root / split / (key + ".json")).read_text()) for key in inputs)
    joined = summary(all_cases)
    save(root / "comparison.json", joined)
    for split in SPLITS:
        if json.loads((root / split / "summary.json").read_text())["failures"]:
            run(
                "diagnose-" + split,
                [py, "scripts/diagnose.py", root / split, root / ("diagnose-" + split)],
            )
    run("edits", [py, "scripts/interventions.py", root / "edits"], "edits")
    run(
        "baseline",
        [
            py,
            "-m",
            "noetome",
            "--tokens",
            "tests/fixtures/pilot-3.json",
            "--request",
            "experiments/baseline.json",
            "--out",
            root / "baseline",
        ],
    )
    run(
        "removal",
        [
            py,
            "-m",
            "noetome",
            "--tokens",
            "tests/fixtures/pilot-3.json",
            "--request",
            "experiments/removal.json",
            "--out",
            root / "removal",
        ],
    )
    for name in ("baseline", "removal"):
        run("check-" + name, [py, "scripts/check_run.py", root / name])
    run("curve", [py, "experiments/curve.py", root / "curve"])
    run("replay", [py, "experiments/stale.py", root / "replay"], "replay")
    run("performance", [py, "scripts/benchmark.py", root / "performance"])
    run("repeat", [py, "scripts/repeat.py", root / "repeat", *(root / s for s in SPLITS)], "repeat")
    run("repeat-edits", [py, "scripts/repeat_edits.py", root / "edits", root / "repeat-edits"])
    statuses = {
        name: json.loads((root / name / "summary.json").read_text())["status"]
        for name in (*SPLITS, "edits", "replay", "repeat", "repeat-edits")
    }
    statuses["portable"] = (
        "PASS"
        if all(statuses[s] == "PASS" for s in (*SPLITS, "edits", "repeat", "repeat-edits"))
        else "FAIL"
    )
    save(root / "decisions.json", statuses)
    print(statuses, flush=True)
    return int("FAIL" in statuses.values())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: scripts/cpu python scripts/suite.py evidence/FRESH")
    sys.exit(main(Path(sys.argv[1])))
