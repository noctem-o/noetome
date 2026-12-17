"""Descriptive R1 diagnostics on execution 0 of a pinned development archive.

No workers or model weights. These post-hoc calculations have no acceptance
limits and do not enter any archive, registered measurement or verifier gate.
"""

import argparse
import json
import os
import struct
import sys
from fractions import Fraction
from pathlib import Path

from . import recheck


def active(data):
    """Valid entries of dense [position, layer, head, key] in original order."""
    return [v for i, (v,) in enumerate(struct.iter_unpack("<d", data)) if i % 4 <= i // 160]


def ordered_shift(probabilities, scale):
    center = 0.0
    for p in probabilities:
        center += p * scale
    return [p * (scale - center) for p in probabilities]


def shift_report(values, scale):
    return {
        "valid": len(values),
        "nonzero": sum(x != 0 for x in values),
        "peak_per_unit": max(map(abs, values)) / scale,
        "raw_hex": [v.hex() for v in values],
    }


def shifts(native, ad_scores, registered):
    import torch

    z = torch.tensor(struct.unpack("<640d", ad_scores), dtype=torch.float64, device="cpu").reshape(
        4, 5, 8, 4
    )
    rows = list(struct.iter_unpack("<4d", native))
    report = {}
    for scale in (1, 3):
        a, b = [], []
        for t in range(4):
            for row in rows[40 * t : 40 * (t + 1)]:
                a.extend(ordered_shift(row[: t + 1], scale))
            scores = z[t, ..., : t + 1]
            _, dy = torch.func.jvp(
                lambda x: torch.softmax(x, dim=-1), (scores,), (torch.full_like(scores, scale),)
            )
            b.extend(dy.flatten().tolist())
        report[str(scale)] = {name: shift_report(vals, scale) for name, vals in (("A", a), ("B", b))}
    for name in "AB":
        report["1"][name]["archived_hex_equal"] = report["1"][name]["raw_hex"] == [
            v.hex() for v in active(registered[name])
        ]
    return report


def k8_central(minus, plus):
    """Difference the signed C384 dyadics before any display rounding."""
    m, e = minus
    n, f = plus
    return (n * Fraction(2) ** f - m * Fraction(2) ** e) * 2**39


def discrepancy(a, b, c):
    a, b = Fraction(a), Fraction(b)
    return {
        "A": float(a),
        "B": float(b),
        "C384_k8": float(c),
        "A-B": float(a - b),
        "A-C": float(a - c),
        "B-C": float(b - c),
        "abs_AC_over_abs_C": float(abs((a - c) / c)) if c else None,
        "abs_BC_over_abs_C": float(abs((b - c) / c)) if c else None,
        "abs_AC_over_abs_AB": float(abs((a - c) / (a - b))) if a != b else None,
    }


def evaluate(root, pin):
    code, body = recheck.inspect(root, "inventory", expect=pin)
    if code or body["role"] != "development":
        raise ValueError("complete pinned development inventory required")
    index = recheck.parse(recheck.read(root / "index.json", 1 << 20, pin))
    rows = {r["id"]: r["record"] for r in index["rows"]}

    def payload(key):
        name = "0-" + key
        directory = root / "branches" / name
        record = recheck.parse(recheck.read(directory / "record.json", 1 << 20, rows[name]))
        raw = recheck.read(directory / "payload.bin", 2 << 20, record["payload"])
        if key.startswith("C"):
            return recheck.decode_frame(raw[: 11 + 29680 * 57], 384, 3, 29680)
        return recheck.separate(recheck.expected(record["spec"], b"", None)[0], raw)

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fp = {key: payload(key) for key in "NAB"}
    row = (3 * 5 + 1) * 8 + 3  # position 3, layer 1, head 3
    probabilities = fp["N"]["primal/attention.probabilities"]
    shift = shifts(probabilities, fp["B"]["primal/attention.scores"], {k: fp[k]["shift"] for k in "AB"})
    size, sha = index["analysis"]["coordinates.json"]
    table = recheck.parse(recheck.read(root / "analysis/coordinates.json", size, sha, exact=True))
    addresses = {(name, tuple(coord)): i for i, (name, coord, _) in enumerate(table)}
    points = {}
    for label in recheck.LABELS:
        minus, plus = [payload(f"C384-{label}-8{sign}") for sign in "mp"]
        points[label] = {}
        for site, width, last in (("attention.probabilities", 4, 2), ("attention.mix.before_O", 8, 3)):
            coord = (3, 1, 3, last)
            idx = addresses[site, coord]
            central = k8_central(minus[idx], plus[idx])
            pos = row * width + last
            a, b = [struct.unpack_from("<d", fp[k][f"push/{label}/{site}"], pos * 8)[0] for k in "AB"]
            points[label][site] = {"indices": coord, **discrepancy(a, b, central)}
    return {
        "role": "retrospective-diagnostic",
        "index": pin,
        "execution": 0,
        "torch": str(torch.__version__),
        "shift": shift,
        "points": points,
        "dominant_probability": {
            key: struct.unpack_from("<d", fp[path]["primal/attention.probabilities"], (row * 4 + 2) * 8)[
                0
            ]
            for key, path in (("A", "N"), ("B", "B"))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expect", required=True)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1 or os.getenv("CUDA_VISIBLE_DEVICES") != "":
        parser.error("use scripts/cpu")
    try:
        print(
            json.dumps(evaluate(args.archive.absolute(), args.expect), allow_nan=False, sort_keys=True)
        )
    except recheck.Integrity as exc:
        print(str(exc), file=sys.stderr)
        return 4
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
