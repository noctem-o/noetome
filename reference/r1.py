"""Launch a fresh upstream process. Authentication happens before upstream parsing."""

import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from noetome.trace import select, unpack

BIN = "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"


def run(ids, trace=True, path="data/stories260K.bin"):
    if not 1 <= len(ids) <= 512 or any(type(i) is not int or not 0 <= i <= 511 for i in ids):
        raise ValueError("upstream token domain")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BIN:
        raise ValueError("never send other files to upstream")
    with TemporaryDirectory(dir="build") as folder:
        model = Path(folder) / "checked.bin"
        model.write_bytes(raw)
        stream = Path(folder) / "events"
        exe = "build/r1-trace" if trace else "build/r1"
        proc = subprocess.run([exe, model, stream, *map(str, ids)], check=True, capture_output=True)
        logits = np.frombuffer(proc.stdout, dtype="<f4").reshape(len(ids), 512)
        info = json.loads(proc.stderr)
        if not trace:
            return {"logits": logits}, info
        arrays, order = unpack(memoryview(stream.read_bytes()), len(ids), select("full", len(ids)))
        if arrays["logits"].tobytes() != proc.stdout:
            raise ValueError("R1 snapshot disagrees with returned logits")
        info["order"] = order
        return arrays, info
