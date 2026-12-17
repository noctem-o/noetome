"""Process guards for Linux x86-64 glibc Python workers. No tensor interpretation."""

import ctypes
import json
import os
import platform
import sys
from contextlib import contextmanager
from pathlib import Path

LIB = ctypes.CDLL(None)
ALL = 61  # glibc FE_ALL_EXCEPT
ENV = ctypes.c_uint32 * 8  # glibc x86-64 fenv_t, MXCSR at byte 28


def snapshot():
    state = ENV()
    if LIB.fegetenv(state):
        raise RuntimeError("cannot read fenv")
    return [LIB.fegetround(), state[7], LIB.fetestexcept(ALL)]


@contextmanager
def measured(computation_threads=None):
    if (platform.machine(), sys.byteorder, platform.libc_ver()[0]) != ("x86_64", "little", "glibc"):
        raise RuntimeError("worker requires x86-64 glibc")
    cpu = list(os.sched_getaffinity(0))
    if len(cpu) != 1:
        raise RuntimeError("pin with scripts/cpu")
    original = ENV()
    if LIB.fegetenv(original) or LIB.fegetexcept():
        raise RuntimeError("masked FP exceptions required")
    try:
        if LIB.feclearexcept(ALL):
            raise RuntimeError("FP flags")
        entry = snapshot()
        if entry[0] or entry[1] & 0xFFC0 != 0x1F80 or entry[2]:
            raise RuntimeError("require nearest, masked exceptions and gradual underflow")
        detail = []
        yield detail
        after = snapshot()
        status = {
            "cpu": cpu[0],
            "threads": computation_threads or len(list(Path("/proc/self/task").iterdir())),
            "pid": os.getpid(),
            "entry": entry,
            "exit": after,
            "detail": detail,
        }
        print("DYN " + json.dumps(status, sort_keys=True, separators=(",", ":")), file=sys.stderr)
        if (
            after[0]
            or after[1] & 0xFFC0 != 0x1F80
            or LIB.fegetexcept()
            or os.sched_getaffinity(0) != set(cpu)
        ):
            raise RuntimeError("changed FP policy or affinity")
    finally:
        if LIB.fesetenv(original):
            raise RuntimeError("cannot restore FP state")


def read_exact(n):
    if len(sys.argv) != 1:
        raise ValueError("worker takes only binary stdin")
    data = sys.stdin.buffer.read(n + 1)
    if len(data) != n:
        raise ValueError("invalid worker packet extent")
    return data
