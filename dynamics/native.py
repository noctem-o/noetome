"""Fresh plain and full calls to the protected FP64 engine. No derivatives."""

import struct
import sys

from noetome.engine import Engine

from .layout import CASE, EVENT_BYTES, ORDER, SITES
from .runtime import measured, read_exact

PROMOTED = "8a3f80010cfa3b72ecbc9a1d6cc1ec2d6ab8a156f8516169b09eb11102120fcf"


def capture(ids, engine):
    if ids != CASE["ids"] or engine.profile != "fp64" or engine.weights_hash != PROMOTED:
        raise ValueError("native identity")
    plain, initial = engine.run(ids)
    full, info = engine.run(ids, "full")
    if (info["order"], info["event_bytes"]) != (ORDER, EVENT_BYTES):
        raise ValueError("native event order or extent")
    if list(full) != SITES or list(plain) != ["logits"]:
        raise ValueError("observed boundaries")
    for name, x in [*full.items(), *plain.items()]:
        axes = CASE["axes"][name]
        if (
            x.dtype.str != "<f8"
            or tuple(n for _, n in axes) != x.shape
            or x.flags.writeable
            or not x.flags.c_contiguous
        ):
            raise ValueError("unrecognised descriptor")
    if plain["logits"].tobytes() != full["logits"].tobytes():
        raise ArithmeticError("observation changed primal")
    detail = [info["event_bytes"]]
    for call in (initial, info):
        for state in (call["entry"], call["exit"]):
            detail.extend([state["rounding"], state["mxcsr"], state["exceptions"]])
    detail.extend([initial["core_ns"], info["core_ns"]])
    return [*full.values(), plain["logits"]], detail


def main():
    ids = list(struct.unpack("<4i", read_exact(16)))
    engine = Engine(profile="fp64")
    with measured() as facts:
        result, detail = capture(ids, engine)
        facts.extend(detail)
    for array in result:
        sys.stdout.buffer.write(array.tobytes())
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
