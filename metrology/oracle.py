"""Private laboratory interchange for the independent, dual-precision MPFR evaluator."""

import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

# Deliberately independent of the inference loader, event schedule and axis helpers.
IMAGE = "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"
NAMES = (
    "embedding",
    "residual.pre",
    "attention.rms.output",
    "attention.q",
    "attention.k",
    "attention.v",
    "attention.q.rotated",
    "attention.k.rotated",
    "attention.scores",
    "attention.probabilities",
    "attention.mix.before_O",
    "attention.output",
    "residual.attention",
    "ffn.rms.input",
    "ffn.rms.output",
    "ffn.w1",
    "ffn.w3",
    "ffn.product",
    "ffn.w2",
    "residual.post",
    "final.rms",
    "logits",
)
HEADER = struct.Struct("<4i")


def shape(site, n):
    if site in (0, 20, 21):
        return (n, 512 if site == 21 else 64)
    if site in (8, 9):
        return (n, 5, 8, n)
    if site in (3, 6, 10):
        return (n, 5, 8, 8)
    if site in (4, 5, 7):
        return (n, 5, 4, 8)
    return (n, 5, 172 if site in (15, 16, 17) else 64)


def request(ids, pair, spec=None):
    """Same binary64 treatment inputs. Donors are evaluated anew in each precision."""
    image = Path("data/stories260K.bin").read_bytes()
    if hashlib.sha256(image).hexdigest() != IMAGE:
        raise ValueError("unrecognized oracle image")
    op, site, layer, t, unit, donor, values = 0, 1, 0, 0, 0, [], []
    if spec is not None:
        site = {"residual.pre": 1, "attention.v": 5, "attention.mix.before_O": 10}[spec["site"]]
        layer, t = spec["layer"], spec["position"]
        unit = spec[{5: "group", 10: "head"}[site]] if site != 1 else 0
        op = {"zero": 1, "scale": 2, "add": 3, "replace": 4}[spec["operation"]]
        if op == 2:
            values = [spec["factor"]]
        elif op == 3:
            values = spec["vector"]
            if len(values) != (64 if site == 1 else 8):
                raise ValueError("oracle add width")
        elif op == 4:
            src = spec["donor"]
            if not 0 <= src["position"] < len(src["tokens"]) <= 512:
                raise ValueError("invalid donor row")
            donor = src["tokens"][: src["position"] + 1]
    if (
        not 1 <= len(ids) <= 512
        or len(pair) != 2
        or pair[0] == pair[1]
        or any(type(i) is not int or not 0 <= i < 512 for i in [*ids, *donor, *pair])
    ):
        raise ValueError("invalid oracle tokens/readout")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError("nonfinite treatment")
    return (
        image
        + struct.pack("<9i", len(ids), op, site, layer, t, unit, len(donor), *pair)
        + np.asarray(ids + donor, dtype="<i4").tobytes()
        + struct.pack("<64d", *values, *([0.0] * (64 - len(values))))
    )


def unpack(stream, n):
    """Double nearest to P200, rounded residual, upward absolute P200/P256 gap."""
    groups = [
        {name: np.zeros(shape(i, n), dtype="<f8") for i, name in enumerate(NAMES)} for _ in range(3)
    ]
    for layer in range(-1, 6):
        sites = [0] if layer == -1 else [20, 21] if layer == 5 else range(1, 20)
        for t in range(n):
            for i in sites:
                width = (
                    8 * (t + 1)
                    if i in (8, 9)
                    else shape(i, n)[-1] * (shape(i, n)[2] if len(shape(i, n)) == 4 else 1)
                )
                if stream.read(16) != HEADER.pack(layer, t, i, width):
                    raise ValueError(f"oracle event at {layer},{t},{i}")
                raw = stream.read(width * 24)
                if len(raw) != width * 24:
                    raise ValueError("short oracle payload")
                chunks = np.frombuffer(raw, "<f8").reshape(width, 3)
                for k, arrays in enumerate(groups):
                    row = arrays[NAMES[i]][t] if layer in (-1, 5) else arrays[NAMES[i]][t, layer]
                    if i in (8, 9):
                        row[:, : t + 1] = chunks[:, k].reshape(8, t + 1)
                    else:
                        row[:] = chunks[:, k].reshape(row.shape)
    if stream.read(1):
        raise ValueError("trailing oracle events")
    for name in NAMES:
        high, low, gap = (a[name] for a in groups)
        if not all(np.isfinite(v).all() for v in (high, low, gap)) or (gap < 0).any():
            raise ValueError("invalid oracle triple")
        if (np.abs(low) > np.abs(np.spacing(high))).any():
            raise ValueError("inconsistent low part")
    return groups


def evaluate(ids, pair, spec=None, *, binary="build/oracle", timeout=600):
    n = len(ids)
    with TemporaryFile(dir="build") as stream:
        p = subprocess.run(
            [binary],
            input=request(ids, pair, spec),
            stdout=stream,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        if p.returncode:
            raise RuntimeError(f"MPFR exited {p.returncode}: {p.stderr[:1000]!r}")
        meta = json.loads(p.stderr)
        if meta["entries"] != 7220 * n + 40 * n * (n + 1):
            raise ValueError("unaccounted oracle entries")
        stream.seek(0)
        high, low, gaps = unpack(stream, n)
    if [float(v) for v in meta["p200"]] != high["logits"][-1, list(pair)].tolist():
        raise ValueError("oracle decimal and binary exports disagree")
    return high, low, gaps, meta
