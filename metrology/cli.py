"""Reproduce the five public examples through the CLI and its on-disk verifier."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from metrology.recheck import digest, read, require
from noetome.engine import PROFILES, Engine
from noetome.experiment import donor_value


def exercise(out):
    out.mkdir(parents=True, exist_ok=False)
    tokens = Path("tests/fixtures/pilot-3.json")
    expected = read(Path("results/001c/foundation.json"))["author_001c_baseline"][
        "pilot_3_cli_numerical_sha256"
    ]
    result = {}
    for profile in PROFILES:
        directory = out / profile
        directory.mkdir()
        rows = {}
        for name, old in expected.items():
            request = Path("experiments") / (name + ".json")
            plan = read(request)
            if name == "group-replacement" and profile != "strict":
                spec = plan["edit"]
                spec["donor"], _ = donor_value(Engine(profile=profile), spec, [1], 0)
                request = directory / "replacement.json"
                request.write_text(json.dumps(plan, indent=2) + "\n")
            path = directory / name
            command = [
                sys.executable,
                "-m",
                "noetome",
                "--profile",
                profile,
                "--tokens",
                tokens,
                "--request",
                request,
                "--out",
                path,
            ]
            subprocess.run(command, check=True)
            verified = subprocess.check_output(
                [sys.executable, "scripts/check_run.py", path], text=True
            ).strip()
            data = read(path / "manifest.json")
            numerical = data["numerical_sha256"]
            require(verified == "PASS " + numerical, (profile, name))
            require(
                data["backend"] == profile
                and data["request"] == plan
                and data["tokens"] == read(tokens),
                "round trip",
            )
            require(profile != "strict" or numerical == old, "strict regression")
            rows[name] = dict(numerical=numerical, manifest=digest(path / "manifest.json"))
        result[profile] = rows
    (out / "checked.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    exercise(p.parse_args().out)
