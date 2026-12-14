"""Private ctypes ABI. Buffers have exact checked extents and stay live through nt_run."""

import ctypes as c
import time
from pathlib import Path

import numpy as np

from .model import Model, sha, tokens
from .trace import select, unpack

F = c.c_float
Int32 = c.c_int32
P = c.c_void_p
Z = c.c_size_t
U = c.c_uint32


class Edit(c.Structure):
    _fields_ = [(name, Int32) for name in ("site", "layer", "pos", "unit", "op", "width")] + [
        ("operand", F * 64),
        ("before", F * 64),
        ("after", F * 64),
        ("applied", Int32),
    ]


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
        return {key: getattr(self, key) for key, _ in self._fields_}


class Engine:
    def __init__(self, model=None, *, profile="strict"):
        self.model = Model() if model is None else model
        self.profile = profile
        self.binary = (
            Path("build")
            / {"strict": "libnoetome.so", "reverse": "reverse.so", "test": "test.so"}[profile]
        )
        self.binary_hash = sha(self.binary.read_bytes())
        self.lib = c.CDLL(str(self.binary))
        self.lib.nt_run.argtypes = [
            P,
            Z,
            P,
            Int32,
            c.POINTER(Edit),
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
        pairs = np.zeros((512, 4, 2), dtype="<f4")
        for t, row in enumerate(pairs):
            self.lib.nt_phase(t, row.ctypes.data)
        return pairs

    def run(self, ids, trace="none", edit=None, *, fault=0):
        ids = np.asarray(tokens(ids), dtype="<i4")
        n = len(ids)
        s = select(trace, n)
        tape = None
        if s.sites:
            raw = np.empty(s.capacity(n), dtype=np.uint8)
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
        weights = self.model.flat
        logits = np.empty((n, 512), dtype="<f4")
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
            arrays, order = unpack(memoryview(raw)[: tape.used], n, s)
            info.update(event_bytes=tape.used, order=order)
            if "logits" in arrays and arrays["logits"].tobytes() != logits.tobytes():
                raise ValueError("R3 snapshot disagrees with returned logits")
        arrays["logits"] = logits
        for a in arrays.values():
            a.flags.writeable = False
        return arrays, info
