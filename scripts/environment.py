"""Nonprivileged host inventory. Re-run under scripts/cpu in a fresh evidence directory."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from noetome.engine import Engine


def command(args):
    try:
        p = subprocess.run(args.split(), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return {"exit": p.returncode, "text": p.stdout.strip()}
    except OSError as e:
        return {"unavailable": str(e)}


def inventory():
    cpudir = f"/sys/devices/system/cpu/cpu{min(os.sched_getaffinity(0))}"
    commands = [
        "git status --short --branch",
        "git rev-parse HEAD",
        "git remote -v",
        "uname -a",
        "cat /etc/os-release",
        "lscpu",
        "cat /proc/sys/kernel/perf_event_paranoid",
        "build/probe",
        "gcc --version",
        "clang --version",
        "ldd --version",
        "ldd build/libnoetome.so",
        "qemu-system-x86_64 --version",
        "lsblk -d -o NAME,SIZE,ROTA,TRAN",
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv",
        "free -b",
        f"cat {cpudir}/cpufreq/scaling_governor",
        f"cat {cpudir}/topology/thread_siblings_list",
    ]
    reports = {key: command(key) for key in commands}
    lib_paths = [
        "/usr/lib/libm.so.6",
        "/usr/lib/libc.so.6",
        "build/r1",
        "build/r1-trace",
        "build/libnoetome.so",
        "build/observed.c",
        sys.executable,
    ]
    for f in Path("build").glob("*.so"):
        if str(f) not in lib_paths:
            lib_paths.append(str(f))
    digests = {
        k: hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in lib_paths if Path(k).is_file()
    }
    settings = {
        k: os.getenv(k)
        for k in [
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "CUDA_VISIBLE_DEVICES",
        ]
    }
    config = np.show_config(mode="dicts")
    a = Engine()
    import torch

    torch.set_num_threads(1)
    np.ones((4, 4)) @ np.ones((4, 4))
    linked = {
        row.split()[-1]
        for row in Path("/proc/self/maps").read_text().splitlines()
        if row.split() and row.split()[-1].startswith("/") and "blas" in row.split()[-1].lower()
    }
    udev = command("udevadm info -q property -p /sys/devices/virtual/dmi/id")
    ram = [
        line
        for line in udev.get("text", "").splitlines()
        if line.startswith("MEMORY_DEVICE_")
        and any(f"_{key}=" in line for key in ("TYPE", "SIZE", "SPEED_MTS", "CONFIGURED_SPEED_MTS"))
    ]
    return {
        "physical_memory": ram,
        "process_tasks": len(os.listdir("/proc/self/task")),
        "loaded_blas": {lib: hashlib.sha256(Path(lib).read_bytes()).hexdigest() for lib in linked},
        "system": reports,
        "binaries": digests,
        "affinity": sorted(os.sched_getaffinity(0)),
        "environment": settings,
        "python": sys.version,
        "numpy": np.__version__,
        "numpy_config": config,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "phase_sha256": hashlib.sha256(a.phases().tobytes()).hexdigest(),
        "fp_probe": a.run([1])[1],
        "logical_threads": os.cpu_count(),
    }


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2, default=str))
