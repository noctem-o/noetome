"""Observations of the measurement process. Configuration is not utilization."""

import os
import platform
from pathlib import Path

import numpy as np

from .model import sha

THREAD_SETTINGS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def tasks():
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


def host(before, after):
    # A sampled process task count includes idle threads. The C loop is serial
    # by design. Neither fact measures how many threads executed instructions.
    cpu = {}
    try:
        first = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
        cpu = {
            k.strip(): v.strip()
            for k, v in (s.split(":", 1) for s in first.splitlines() if ":" in s)
        }
    except OSError:
        pass
    libm = None
    try:
        paths = {
            Path(row.split()[-1])
            for row in Path("/proc/self/maps").read_text().splitlines()
            if row.endswith("/libm.so.6")
        }
        if len(paths) == 1:
            libm = sha(paths.pop().read_bytes())
    except OSError:
        pass
    return {
        "os": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "load_average": list(os.getloadavg()),
        "cpu": cpu.get("model name"),
        "flags_first_cpu": cpu.get("flags", "").split(),
        "libc": list(platform.libc_ver()),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "threads": {
            "configured": {k: os.getenv(k) for k in THREAD_SETTINGS},
            "process_tasks_before": before,
            "process_tasks_after": after,
            "executed": None,
        },
        "libm_sha256": libm,
    }


def build_record(binary):
    from .model import decode

    record = decode(binary.with_name(binary.name + ".json").read_bytes())
    command = record["command"]
    if (
        command.count("-o") != 1
        or command[command.index("-o") + 1 :][:1] != [str(binary)]
        or record["sha256"] != sha(binary.read_bytes())
        or any(
            sha(Path(path).read_bytes()) != expected for path, expected in record["inputs"].items()
        )
    ):
        raise ValueError(f"stale build or receipt for {binary}, rebuild with make -B")
    return record


def sources():
    return {str(p): sha(p.read_bytes()) for p in sorted(Path("noetome").glob("*.py"))}
