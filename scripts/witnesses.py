"""Reproduce the v1 incompatibility with R1 and R2 only, without loading R3 or its trace reader."""

import hashlib
import json
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from reference import fp64


def upstream(model, case):
    ids, index, name = case["ids"], case["index"], case["site"]
    if not 1 <= len(ids) <= 512 or any(type(i) is not int or not 0 <= i < 512 for i in ids):
        raise ValueError("ID domain")
    with TemporaryDirectory(dir="build") as root:
        path = Path(root) / "checked.bin"
        path.write_bytes(model)
        stream = Path(root) / "events"

        def run(exe):
            return subprocess.run(
                [exe, path, stream, *map(str, ids)], capture_output=True, check=True
            ).stdout

        plain = run("build/r1")
        if len(plain) != len(ids) * 512 * 4 or run("build/r1-trace") != plain:
            raise ValueError("instrumentation perturbed logits")
        # For logits use the unmodified upstream result, without decoding any events.
        if name == "logits":
            return struct.unpack_from("<f", plain, 4 * (index[0] * 512 + index[1]))[0]
        if name == "final.rms":
            target = (index[0], -1, 20, -1, 64)
        elif name == "attention.rms.output":
            target = (index[0], index[1], 2, -1, 64)
        else:
            raise ValueError(name)
        # Separate minimal reader. Locate a single raw SNAP event directly, no unpack().
        matches = []
        end = stream.stat().st_size
        with stream.open("rb") as f:
            while f.tell() < end:
                event = struct.unpack("<5i", f.read(20))
                count = event[-1]
                if not 1 <= count <= 512 or f.tell() + count * 4 > end:
                    raise ValueError("malformed event")
                if event == target:
                    matches.append(struct.unpack("<64f", f.read(256))[index[-1]])
                else:
                    f.seek(4 * count, 1)
        if len(matches) != 1:
            raise ValueError(f"{target} occurs {len(matches)} times")
        return matches[0]


def main():
    model = Path("data/stories260K.bin").read_bytes()
    if (
        hashlib.sha256(model).hexdigest()
        != "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"
    ):
        raise ValueError("wrong binary")
    cases = json.loads(Path("tests/fixtures/witnesses.json").read_text())
    w = fp64.weights()
    wide = {name: x.astype(np.longdouble) for name, x in w.items()}
    if np.finfo(np.longdouble).nmant <= np.finfo(float).nmant:
        raise ValueError("extended precision control unavailable")
    results = []
    for case in cases:
        site, idx, ids = case["site"], tuple(case["index"]), case["ids"]
        a = upstream(model, case)
        b = float(fp64.evaluate(w, ids)[site][idx])
        phases = np.exp(
            np.clongdouble(1j)
            * np.outer(
                np.arange(len(ids), dtype=np.longdouble),
                np.longdouble(10) ** -np.arange(4, dtype=np.longdouble),
            )
        )
        extended = float(fp64.evaluate(wide, ids, phase_override=phases, wide=True)[site][idx])
        bound = (5e-5 if site == "logits" else 2e-5) + 2e-5 * abs(b)
        excess = abs(a - b) - bound
        exact = a == case["upstream"] and b == case["fp64"]
        results.append(
            dict(
                fixture=case["fixture"],
                site=site,
                index=idx,
                upstream=a,
                fp64=b,
                error=abs(a - b),
                limit=bound,
                excess=excess,
                extended=extended,
                recorded_match=exact,
                conflict=excess > 0 and abs(a - extended) > bound,
            )
        )
    ok = len(results) == 6 and all(r["conflict"] and r["recorded_match"] for r in results)
    print(
        json.dumps(
            {
                "reproduced": ok,
                "longdouble_bits": np.finfo(np.longdouble).nmant + 1,
                "witnesses": results,
            },
            indent=2,
            allow_nan=False,
            default=int,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
