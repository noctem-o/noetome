"""Verify the run by recomputing the request, including untraced donor resolution."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from noetome.engine import PROFILES, Engine
from noetome.experiment import run_to
from noetome.model import decode, sha


def verify(directory):
    root = Path(directory)
    old = decode((root / "manifest.json").read_text())
    if old["format"] != "noetome.run.v2" or old["backend"] not in PROFILES:
        raise ValueError("unknown measurement profile or format, use matching revision")
    engine = Engine(profile=old["backend"])
    with TemporaryDirectory(dir="build") as folder:
        new = run_to(old["tokens"], old["request"], Path(folder) / "check", engine)
    if new.keys() != old.keys():
        raise ValueError("manifest fields")
    # Timings, passive task samples and load can differ on a verification run.
    # Require the numerical environment, even on a short insensitive request.
    for key in ("cpu", "flags_first_cpu", "libc", "libm_sha256", "numpy", "python"):
        if old["host"][key] != new["host"][key]:
            raise ValueError(f"numerical environment differs at {key}")
    if old["host"]["threads"]["executed"] is not None:
        raise ValueError("executing thread count is unmeasured")
    for key in new:
        if key in {
            "started_utc",
            "elapsed_ns_before_index",
            "host",
            "process_peak_kib",
            "execution",
        }:
            continue
        if old[key] != new[key]:
            raise ValueError(f"manifest differs at {key}")
    for boundary in ("entry", "exit"):
        saved = old["execution"][boundary]
        fresh = new["execution"][boundary]
        if (saved["mxcsr"] ^ fresh["mxcsr"]) & ~63 or any(
            saved[k] != fresh[k] for k in ("ftz", "daz", "rounding")
        ):
            raise ValueError(f"FP control mismatch at {boundary}")
    if old["execution"]["exit"]["exceptions"] != new["execution"]["exit"]["exceptions"]:
        raise ValueError("FP exception mismatch")
    for key in ("order", "event_bytes"):
        if old["execution"][key] != new["execution"][key]:
            raise ValueError(f"event mismatch at {key}")
    for name, entry in new["tensors"].items():
        if sha((root / entry["file"]).read_bytes()) != entry["sha256"]:
            raise ValueError(f"altered tensor {name}")
    return new["numerical_sha256"]


if __name__ == "__main__":
    print("PASS", verify(sys.argv[1]))
