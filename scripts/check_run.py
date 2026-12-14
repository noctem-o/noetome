"""Verify the run by recomputing the request, including untraced donor resolution."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from noetome.experiment import run_to
from noetome.model import decode, sha


def verify(directory):
    root = Path(directory)
    old = decode((root / "manifest.json").read_text())
    with TemporaryDirectory(dir="build") as folder:
        new = run_to(old["tokens"], old["request"], Path(folder) / "check")
    for key in new:
        if key in {"started_utc", "elapsed_ns_before_index", "host", "process_peak_kib", "execution"}:
            continue
        if old[key] != new[key]:
            raise ValueError(f"manifest differs at {key}")
    for key in ("order", "event_bytes"):
        if old["execution"][key] != new["execution"][key]:
            raise ValueError(f"event mismatch at {key}")
    for name, entry in new["tensors"].items():
        if sha((root / entry["file"]).read_bytes()) != entry["sha256"]:
            raise ValueError(f"altered tensor {name}")
    return new["numerical_sha256"]


if __name__ == "__main__":
    print("PASS", verify(sys.argv[1]))
