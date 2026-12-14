"""Private ctypes ABI. Buffers have exact checked extents and stay live through nt_run."""

import ctypes as c
import time
from pathlib import Path

import numpy as np

from .model import Model, sha, tokens
from .provenance import build_record
from .trace import select, unpack

Int32 = c.c_int32
P = c.c_void_p
Z = c.c_size_t
U = c.c_uint32


PROFILES = {"strict": "libnoetome.so", "phase64": "phase64.so", "fp64": "fp64.so"}
BINARIES = {**PROFILES, "reverse": "reverse.so", "test": "test.so"}


def edit_fields(scalar):
    header = [(name, Int32) for name in ("site", "layer", "pos", "unit", "op", "width")]
    return (
        header + [(k, scalar * 64) for k in ("operand", "before", "after")] + [("applied", Int32)]
    )


class Edit(c.Structure):
    _fields_ = edit_fields(c.c_float)
    dtype = np.dtype("<f4")


class Edit64(c.Structure):
    _fields_ = edit_fields(c.c_double)
    dtype = np.dtype("<f8")


class Tape(c.Structure):
    _fields_ = [
        ("data", P),
        ("capacity", Z),
        ("used", Z),
        ("sites", U),
        ("pos", Int32),
        ("layer", Int32),
        ("head", Int32),
        ("group", Int32),
        ("error", Int32),
    ]


class State(c.Structure):
    _fields_ = [("rounding", U), ("mxcsr", U), ("exceptions", U)]

    def fields(self):
        return dict(
            rounding=self.rounding,
            mxcsr=self.mxcsr,
            exceptions=self.exceptions,
            ftz=bool(self.mxcsr & 0x8000),
            daz=bool(self.mxcsr & 0x0040),
        )


class Engine:
    def __init__(self, model=None, *, profile="strict"):
        self.model = Model() if model is None else model
        self.profile = profile
        if profile not in BINARIES:
            raise ValueError("unknown execution profile")
        self.edit_type = Edit64 if profile == "fp64" else Edit
        self.dtype = self.edit_type.dtype
        self.binary = Path("build") / BINARIES[profile]
        self.build = build_record(self.binary)
        self.binary_hash = self.build["sha256"]
        self.lib = c.CDLL(str(self.binary))
        try:
            if profile == "fp64":
                self.lib.nt_run = self.lib.nt_run_f64
                self.lib.nt_phase = self.lib.nt_phase_f64
            else:
                getattr(self.lib, "nt_run")
                getattr(self.lib, "nt_phase")
        except AttributeError as exc:
            raise ValueError("wrong scalar ABI") from exc
        weights = self.model.flat
        if profile == "fp64":
            weights = np.frombuffer(weights.astype(self.dtype).tobytes(), self.dtype)
        if weights.flags.writeable or not weights.flags.aligned or weights.dtype != self.dtype:
            raise ValueError("incompatible weights")
        self.weights = weights
        self.weights_hash = sha(weights.tobytes())
        self.lib.nt_run.argtypes = [
            P,
            Z,
            P,
            Int32,
            c.POINTER(self.edit_type),
            c.POINTER(Tape),
            P,
            Z,
            c.POINTER(State),
            Int32,
        ]
        self.lib.nt_run.restype = Int32
        self.lib.nt_phase.argtypes = [Int32, P]
        self.lib.nt_phase.restype = None

    def phases(self):
        pairs = np.zeros((512, 4, 2), dtype=self.dtype)
        for t, row in enumerate(pairs):
            self.lib.nt_phase(t, row.ctypes.data)
        return pairs

    def run(self, ids, trace="none", edit=None, *, fault=0):
        ids = np.asarray(tokens(ids), dtype="<i4")
        n = len(ids)
        s = select(trace, n)
        tape = None
        if s.sites:
            raw = np.empty(s.capacity(n, self.dtype.itemsize), dtype=np.uint8)
            tape = Tape(
                raw.ctypes.data,
                raw.size,
                0,
                sum(1 << i for i in s.sites),
                s.position,
                s.layer,
                s.head,
                s.group,
                0,
            )
        weights = self.weights
        logits = np.empty((n, 512), dtype=self.dtype)
        states = (State * 2)()
        start = time.perf_counter_ns()
        status = self.lib.nt_run(
            weights.ctypes.data,
            weights.size,
            ids.ctypes.data,
            n,
            edit,
            tape,
            logits.ctypes.data,
            logits.size,
            states,
            fault,
        )
        elapsed = time.perf_counter_ns() - start
        if status:
            reason = (
                "",
                "invalid buffers, IDs or edit",
                "unsupported floating-point environment",
                "cache allocation",
                "trace capacity",
                "edit count",
                "non-finite result",
                "invalid, division by zero or overflow inside the trajectory",
            )
            raise ValueError(reason[status])
        info = {
            "entry": states[0].fields(),
            "exit": states[1].fields(),
            "core_ns": elapsed,
            "event_bytes": 0,
            "order": None,
        }
        arrays = {}
        if tape is not None:
            arrays, order = unpack(memoryview(raw)[: tape.used], n, s, self.dtype)
            info.update(event_bytes=tape.used, order=order)
            if "logits" in arrays and arrays["logits"].tobytes() != logits.tobytes():
                raise ValueError("R3 snapshot disagrees with returned logits")
        arrays["logits"] = logits
        for a in arrays.values():
            a.flags.writeable = False
        return arrays, info
