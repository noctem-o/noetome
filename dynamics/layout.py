"""Writer's fixed v1 layout. No evaluation or verification logic."""

import json
import struct
from hashlib import sha256
from math import prod
from pathlib import Path

SCHEMA = "noetome.dyn.v1"
PARENT = "ca55d582c22a6c603b72562875298a06e61cd396"
CASE = json.loads(Path(__file__).with_name("case.json").read_bytes())
SITES = CASE["site_order"]
VALID = 29680
EVENT_BYTES = 253680


def encode(item):
    return json.dumps(item, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def digest(data):
    return sha256(data).hexdigest()


def native_order():
    headers = bytearray()

    def emit(site, count, layer=-1, head=-1):
        headers.extend(struct.pack("<5i", t, layer, site, head, count))

    for t in range(4):
        emit(0, 64)
        for l in range(5):
            for i, w in enumerate((64, 64, 64, 32, 32, 64, 32), 1):
                emit(i, w, l)
            for head in range(8):
                emit(8, t + 1, l, head)
                emit(9, t + 1, l, head)
                emit(10, 8, l, head)
            for i, w in enumerate((64, 64, 64, 64, 172, 172, 172, 64, 64), 11):
                emit(i, w, l)
        emit(20, 64)
        emit(21, 512)
    return digest(headers)


ORDER = native_order()


def schedule():
    """One process per item. Run number is outside the stable key."""
    for key in ("N", "A", "B"):
        yield {"key": key, "path": key, "p": 53, "direction": None, "k": None, "sign": 0}
    for p in CASE["precision"]:
        yield {"key": f"C{p}", "path": "C", "p": p, "direction": None, "k": None, "sign": 0}
        for name in CASE["labels"]:
            for k in [8] if name == "zero" else range(9):
                for sign, side in ((-1, "m"), (1, "p")):
                    yield {
                        "key": f"C{p}-{name}-{k}{side}",
                        "path": "C",
                        "p": p,
                        "direction": name,
                        "k": k,
                        "sign": sign,
                    }


def plan():
    return [f"{iteration}-{s['key']}" for iteration in (0, 1) for s in schedule()]


def exact_input(spec):
    p = spec["p"]
    direction = spec["direction"]
    if direction is None:
        return struct.pack("<4sHBI", b"DYI1", p, 0, 0)
    raw = bytearray(struct.pack("<4sHBI", b"DYI1", p, 1, 64))
    for j in range(64):
        factor = 0
        if direction == "e5":
            factor = int(j == 5)
        elif direction == "alternating":
            factor = (-1) ** j
        exp = CASE["steps"][spec["k"]] - (3 if direction == "alternating" else 0)
        raw.extend(struct.pack("<Bq", int(spec["sign"] * factor < 0), exp - p + 1 if factor else 0))
        raw.extend((abs(factor) << (p - 1)).to_bytes(p // 8, "little"))
    return bytes(raw)


def request(spec, native=None):
    path = spec["path"]
    if path == "C":
        return exact_input(spec)
    body = struct.pack("<4i", *CASE["ids"])
    if path == "N":
        return body
    for vector in [*CASE["directions"], CASE["probe"]]:
        body += struct.pack("<64d", *vector)
    if path == "B":
        return body
    if path != "A" or native is None:
        raise ValueError("A requires the authenticated native payload")
    return b"DYA1f64\0" + bytes.fromhex(ORDER + digest(native)) + body + native


def outputs(spec):
    def array(label, *axes):
        return label, [a for a, _ in axes], [n for _, n in axes], "<f8"

    def sites(role):
        for name in SITES:
            yield array(role + "/" + name, *CASE["axes"][name])

    path = spec["path"]
    if path == "C":
        p = spec["p"]
        yield "endpoint", ["valid"], [VALID], f"DYO1.{p}.3"
        if spec["direction"] is not None:
            for tag, kind in [("before", 4), ("after", 5)]:
                yield tag, ["channel"], [64], f"DYO1.{p}.{kind}"
        return
    if path in ("N", "B"):
        yield from sites("primal")
    if path == "N":
        yield array("plain", ("position", 4), ("channel", 512))
        return
    for role in ("push",) if path == "A" else ("push", "conditional"):
        for label in CASE["labels"]:
            yield from sites(role + "/" + label)
    if path == "A":
        yield array("phase", ("position", 4), ("pair", 4), ("cos_sin", 2))
        yield array("radius_inverse", ("position", 4), ("layer", 5), ("norm", 2))
        yield array("final_inverse", ("position", 4))
        yield array("sigmoid", ("position", 4), ("layer", 5), ("channel", 172))
    else:
        yield array("pull", ("probe", 6), ("position", 4), ("channel", 64))
    yield array("shift", ("position", 4), ("layer", 5), ("head", 8), ("key", 4))
    for role in ("before", "after"):
        yield array(role, ("direction", 3), ("channel", 64))
    yield array("slope", ("direction", 3))


def size(shape, dtype):
    if dtype == "<f8":
        return prod(shape) * 8
    return 11 + prod(shape) * (9 + int(dtype.split(".")[1]) // 8)


def describe(spec, data):
    offset = 0
    fields = []
    for name, axes, shape, dtype in outputs(spec):
        length = size(shape, dtype)
        chunk = memoryview(data)[offset : offset + length]
        fields.append(
            {
                "name": name,
                "axes": axes,
                "shape": shape,
                "dtype": dtype,
                "offset": offset,
                "size": length,
                "sha256": digest(chunk),
            }
        )
        offset += length
    if offset != len(data):
        raise ValueError("payload extent")
    return fields


def stable(case, spec, order, request_hash, fields):
    """Stable across two fresh launches. No receipt or timing metadata."""
    h = sha256()
    for part in [
        b"noetome.dyn.v1",
        encode(case),
        encode(spec),
        encode(order),
        bytes.fromhex(request_hash),
        *(encode(f) for f in fields),
    ]:
        h.update(struct.pack("<I", len(part)))
        h.update(part)
    return h.hexdigest()
