"""Read-only v1 verifier. No producer, evaluator or comparator imports."""

import argparse
import json
import math
import re
import stat
import struct
import sys
from hashlib import sha256
from pathlib import Path

VERSION = "noetome.dyn.v1"
PARENT = "ca55d582c22a6c603b72562875298a06e61cd396"
CASE_HASH = "e71dedd459bc5487aeaf140627dd9bf37da746aa3d3a202e366f22c2deb65225"
GATES = {
    "P.D1": None,
    "P.gains": "P.D1",
    "S.D1": "P.D1",
    "F.D1": "P.D1",
    "S.spectra": "S.D1",
    "F.effects": "F.D1",
}
NEEDS = {"D2": "P.gains", "D3": "S.spectra", "D4d": "P.gains", "D4o": "S.spectra", "D5": "F.effects"}
SCOPES = ["inventory", "engineering", "qualification", *NEEDS]


class Integrity(Exception):
    """Contradiction or damage in a declared artifact."""


def require(condition, why):
    if not condition:
        raise Integrity(why)


def number(x, minimum=0, maximum=(1 << 63) - 1):
    return type(x) is int and minimum <= x <= maximum


def keys(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), "closed keys " + names)


def token(value, length=64):
    require(type(value) is str and re.fullmatch(f"[0-9a-f]{{{length}}}", value), "hex identity")
    return value


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def same(x, y, label):
    require(canon(x) == canon(y), label)  # In particular true, 1 and 1.0 are distinct.


def hexd(raw):
    return sha256(raw).hexdigest()


def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate key")
    return d


def invalid(_):
    raise Integrity("nonfinite JSON")


def parse(data):
    try:
        obj = json.loads(data, object_pairs_hook=unique, parse_constant=invalid)
        require(canon(obj) == data, "noncanonical JSON")
        return obj
    except (ValueError, RecursionError, OverflowError) as exc:
        raise Integrity("invalid JSON encoding or depth") from exc


def read(path, limit, expected=None, exact=False):
    try:
        st = path.lstat()
    except FileNotFoundError as exc:
        raise Integrity("missing " + path.name) from exc
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "unsafe file " + path.name)
    require(st.st_size <= limit and (not exact or st.st_size == limit), "length " + path.name)
    with path.open("rb") as f:
        data = f.read(limit + 1)
    require(len(data) == st.st_size, "changed file")
    if expected is not None:
        require(hexd(data) == token(expected), "hash " + path.name)
    return data


def directory(path, allowed, complete=True):
    require(not path.is_symlink() and path.is_dir(), "directory " + path.name)
    actual = set()
    for p in path.iterdir():
        require(not p.is_symlink() and p.name in allowed, "unexpected entry " + p.name)
        actual.add(p.name)
    if complete:
        require(actual == set(allowed), "missing entry in " + path.name)
    return actual


def decide(scope, gate, decisions, adverse=False, missing=False):
    """Dependency truth table. Only tests can supply synthetic qualification evidence."""
    dependency = GATES[gate] if scope == "qualification" else NEEDS.get(scope)
    while dependency is not None:
        if decisions.get(dependency) != 0:
            return 3
        dependency = GATES[dependency]
    return 1 if adverse else 3 if missing else 0


def branch_hash(case, spec, order, request_sha, fields):
    stream = bytearray()
    for item in [
        VERSION.encode(),
        canon(case),
        canon(spec),
        canon(order),
        bytes.fromhex(request_sha),
        *map(canon, fields),
    ]:
        stream += len(item).to_bytes(4, "little") + item
    return hexd(stream)


SITES = [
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
]
LABELS = ("e5", "alternating", "zero")
WIDTH = (64, 64, 64, 8, 8, 8, 8, 8, 4, 4, 8, 64, 64, 64, 64, 172, 172, 172, 64, 64, 64, 512)


def axes(i):
    a, shape = ["position"], [4]
    if 0 < i < 20:
        a.append("layer")
        shape.append(5)
    if i in (4, 5, 7):
        a.append("group")
        shape.append(4)
    if i in (3, 6, 8, 9, 10):
        a.append("head")
        shape.append(8)
    return a + ["key" if i in (8, 9) else "channel"], shape + [WIDTH[i]]


def events():
    wire = sha256()
    count = 0
    for t in range(4):
        entries = [(-1, 0, -1, 64)]
        for layer in range(5):
            entries += [(layer, j, -1, 32 if j in (4, 5, 7) else 64) for j in range(1, 8)]
            entries += [(layer, j, h, 8 if j == 10 else t + 1) for h in range(8) for j in range(8, 11)]
            entries += [(layer, j, -1, WIDTH[j]) for j in range(11, 20)]
        entries.extend([(-1, 20, -1, 64), (-1, 21, -1, 512)])
        for fields in entries:
            wire.update(struct.pack("<iiiii", t, *fields))
            count += 20 + 8 * fields[-1]
    return wire.hexdigest(), count


def calls():
    for k in "NAB":
        yield {"key": k, "path": k, "p": 53, "direction": None, "k": None, "sign": 0}
    for bits in (160, 256, 384):
        name = "C" + str(bits)
        yield {"key": name, "path": "C", "p": bits, "direction": None, "k": None, "sign": 0}
        for n in range(38):
            v = LABELS[n // 18]
            step = 8 if n >= 36 else (n % 18) // 2
            key = f"{name}-{v}-{step}" + ("p" if n % 2 else "m")
            yield {
                "key": key,
                "path": "C",
                "p": bits,
                "direction": v,
                "k": step,
                "sign": 1 if n % 2 else -1,
            }


def expected(spec, request, manifest):
    path = spec["path"]
    fields = []

    def add(name, names, *sizes):
        fields.append((name, names.split(), list(sizes), "<f8"))

    def trace(role):
        for j, name in enumerate(SITES):
            fields.append((role + "/" + name, *axes(j), "<f8"))

    order, size = events() if path in ("A", "N") else (None, 0)
    if path == "C":
        p = spec["p"]
        fields.append(("endpoint", ["valid"], [29680], f"DYO1.{p}.3"))
        if spec["direction"] is not None:
            fields.extend(
                [
                    ("before", ["channel"], [64], f"DYO1.{p}.4"),
                    ("after", ["channel"], [64], f"DYO1.{p}.5"),
                ]
            )
        return fields, order, size, ["build/dyn-mpfr"]
    if path != "A":
        trace("primal")
    if path == "N":
        add("plain", "position channel", 4, 512)
        return fields, order, size, ["python", "-m", "dynamics.native"]
    for key in LABELS:
        trace("push/" + key)
    if path == "B":
        for key in LABELS:
            trace("conditional/" + key)
        add("pull", "probe position channel", 6, 4, 64)
        command = ["python", "-m", "dynamics.ad"]
    else:
        add("phase", "position pair cos_sin", 4, 4, 2)
        add("radius_inverse", "position layer norm", 4, 5, 2)
        add("final_inverse", "position", 4)
        add("sigmoid", "position layer channel", 4, 5, 172)
        command = ["build/dyn-tangent", hexd(request)]
    add("shift", "position layer head key", 4, 5, 8, 4)
    add("before", "direction channel", 3, 64)
    add("after", "direction channel", 3, 64)
    add("slope", "direction", 3)
    return fields, order, size, command


def decode_frame(data, p, kind, count):
    require(p in (160, 200, 256, 384), "precision")
    stride = p // 8 + 9
    require(len(data) == 11 + count * stride, "wire extent")
    require(
        struct.unpack_from("<4sHBI", data) == (b"DYI1" if kind in (0, 1) else b"DYO1", p, kind, count),
        "wire header",
    )
    out = []
    for i in range(11, len(data), stride):
        sign, e = struct.unpack_from("<Bq", data, i)
        require(sign <= 1 and -65536 <= e <= 65536, "dyadic bounds")
        value = int.from_bytes(data[i + 9 : i + stride], "little")
        require(value.bit_length() == p if value else e == 0, "noncanonical dyadic")
        out.append((-value if sign else value, e))
    return out


def check_endpoint_request(data, spec):
    p = spec["p"]
    name = spec["direction"]
    if name is None:
        decode_frame(data, p, 0, 0)
        return
    for j, (z, e) in enumerate(decode_frame(data, p, 1, 64)):
        if name == "zero" or (name == "e5" and j != 5):
            require(z == 0 and data[11 + j * (p // 8 + 9)] == 0, "positive null operand")
        else:
            negative = (name == "alternating" and j % 2) != (spec["sign"] < 0)
            power = -8 - 4 * spec["k"] - (3 if name == "alternating" else 0)
            require(
                e + p - 1 == power and abs(z) == 2 ** (p - 1) and (z < 0) == negative,
                "wrong signed displacement",
            )


def development(m):
    require(hexd(canon(m["case"])) == CASE_HASH, "unregistered case")
    source = m["source"]
    keys(source, "commit tree files")
    token(source["commit"], 40)
    token(source["tree"], 40)
    require(
        type(source["files"]) is dict and "dynamics/case.json" in source["files"], "source identities"
    )
    for name, v in source["files"].items():
        require(
            re.fullmatch(r"[\w./-]+", name) and not name.startswith("/") and ".." not in name,
            "source path",
        )
        token(v)
    env = m["environment"]
    keys(env, "cpu threads os machine model python numpy torch mpfr gmp")
    require(number(env["cpu"], 0, 65535) and number(env["threads"], 1, 1), "CPU profile")
    for name in set(env) - {"cpu", "threads"}:
        require(type(env[name]) is str and 0 < len(env[name]) <= 256, "environment")
    build = m["build"]
    keys(build, "binaries weights promoted libraries python")
    keys(build["binaries"], "build/fp64.so build/dyn-tangent build/dyn-mpfr")
    token(build["python"])
    token(build["promoted"])
    keys(build["weights"], "stories260K.bin stories260K.pt tok512.bin tok512.model")
    require(type(build["libraries"]) is dict and build["libraries"], "libraries")
    for lib in [*build["weights"].values(), *build["libraries"].values()]:
        token(lib)
    for name, receipt in build["binaries"].items():
        keys(receipt, "command driver_sha256 version inputs sha256")
        cmd = receipt["command"]
        require(
            type(cmd) is list
            and all(type(a) is str for a in cmd)
            and cmd.count("-o") == 1
            and cmd[cmd.index("-o") + 1 :][:1] == [name],
            "binary target",
        )
        token(receipt["driver_sha256"])
        token(receipt["sha256"])
        require(type(receipt["inputs"]) is dict and receipt["inputs"], "build inputs")
        for f, v in receipt["inputs"].items():
            require(source["files"].get(f) == token(v), "source binding")
    return list(calls())


def collect(collection, label, spec, data, request, status, scope):
    # Additional numerical reconstruction is installed in the separate verifier stage.
    if spec["path"] == "C":
        check_endpoint_request(request, spec)
    return []


def check_analysis(root, index, collection, adverse, scope):
    raise NotImplementedError("production analysis not yet available")


def fixture_contract():
    case = {"ids": [1, 2], "target": "toy", "limit": 0}
    spec = {"key": "toy", "path": "fixture", "p": 53, "direction": None, "k": None, "sign": 0}
    fields = [
        ("attention.scores", ["position", "layer", "head", "key"], [2, 1, 1, 2], "<f8"),
        ("residual.attention", ["position", "layer", "channel"], [2, 1, 1], "<f8"),
        ("ffn.rms.input", ["position", "layer", "channel"], [2, 1, 1], "<f8"),
    ]
    return case, spec, fields


def check_toy(payload, request):
    require(request == struct.pack("<2i", 1, 2), "toy identity")
    require(payload[8:16] == bytes(8), "padding sign or value")
    require(payload[32:48] == payload[48:64], "duplicate boundary")
    return [] if struct.unpack("<8d", payload) == (1, 0, 3, 4, 1, 2, 1, 2) else ["toy numerical"]


def bind_fields(fields, wanted, data):
    require(type(fields) is list and len(fields) == len(wanted), "field count")
    offset = 0
    for field, (name, axes, shape, dtype) in zip(fields, wanted):
        n = math.prod(shape)
        width = 8 * n if dtype == "<f8" else 11 + n * (9 + int(dtype.split(".")[1]) // 8)
        end = offset + width
        same(
            field,
            {
                "name": name,
                "axes": axes,
                "shape": shape,
                "dtype": dtype,
                "offset": offset,
                "size": width,
                "sha256": hexd(data[offset:end]),
            },
            "tensor " + name,
        )
        offset = end
    require(offset == len(data), "extent or surplus bytes")


def receipt_info(row, i, manifest, attempt, build, stable, log, cmd, cpu, path, seen):
    keys(
        row,
        "id ordinal attempt manifest build launch pid start_ns end_ns elapsed_ns rss_kib "
        "status stderr code stable command",
    )
    same(
        [
            row[k]
            for k in (
                "id",
                "ordinal",
                "attempt",
                "manifest",
                "build",
                "stable",
                "command",
                "stderr",
                "code",
            )
        ],
        [path, i, attempt, manifest, build, stable, cmd, hexd(log), 0],
        "process binding",
    )
    for key in ("start_ns", "end_ns", "elapsed_ns", "rss_kib", "pid"):
        require(number(row[key], 1), "receipt " + key)
    require(row["start_ns"] >= seen["end"] and row["end_ns"] >= row["start_ns"], "time order")
    seen["end"] = row["end_ns"]
    token(row["launch"], 32)
    for k in ("pid", "launch"):
        require(row[k] not in seen[k], "duplicate " + k)
        seen[k].add(row[k])
    status = row["status"]
    keys(status, "pid cpu threads entry exit detail")
    same([status["pid"], status["cpu"], status["threads"]], [row["pid"], cpu, 1], "child identity")
    for k in ("entry", "exit"):
        x = status[k]
        require(type(x) is list and len(x) == 3 and all(number(y, 0, 65535) for y in x), "FP fields")
    require(type(status["detail"]) is list and all(number(d) for d in status["detail"]), "child facts")
    lines = [x[4:] for x in log.splitlines() if x.startswith(b"DYN ")]
    require(len(lines) == 1, "child status record")
    same(parse(lines[0]), status, "child status bytes")


def inspect(root, scope, gate=None, expect=None):
    if not root.exists() and not root.is_symlink():
        raise FileNotFoundError("archive root")
    require(root.is_dir() and not any(p.is_symlink() for p in [root, *root.parents]), "unsafe root")
    if not (root / "index.json").exists() and not (root / "index.json").is_symlink():
        require(expect is None, "missing pinned index")
        return 3, {"reason": "no index"}
    raw = read(root / "index.json", 1 << 20, expect)
    index = parse(raw)
    keys(index, "schema attempt manifest state reason rows analysis")
    require(index["schema"] == VERSION, "index version")
    attempt = token(index["attempt"], 32)
    manifest_sha = token(index["manifest"])
    m = parse(read(root / "manifest.json", 2 << 20, manifest_sha))
    keys(m, "schema role case plan parent source build environment")
    require(m["schema"] == VERSION and m["parent"] == PARENT, "manifest version or parent")
    toy = m["role"] == "fixture"
    if toy:
        case, spec, layout = fixture_contract()
        same(m["case"], case, "toy")
        same([m["source"], m["build"], m["environment"]], [None, {}, {"cpu": 2}], "toy metadata")
        schedule = [spec]
    else:
        require(m["role"] == "development", "role")
        schedule = development(m)
    build = hexd(canon(m["build"]))
    ids = [str(r) + "-" + s["key"] for r in (0, 1) for s in schedule]
    same(m["plan"], ids, "plan")
    rows = index["rows"]
    require(type(rows) is list and len(rows) == len(ids), "index count")
    require(index["state"] in ("open", "interrupted", "complete"), "index state")
    closed = index["state"] == "complete"
    require(
        index["reason"]
        in (["error", "interrupt", "analysis"] if index["state"] == "interrupted" else [None]),
        "index reason",
    )
    require(closed or (index["analysis"] is None and expect is None), "incomplete final claim")
    top = {"manifest.json", "index.json", "branches", "receipts"}
    if not toy and closed:
        top.add("analysis")
    directory(root, top if closed or toy else top | {"analysis"}, closed)
    written = set()
    allowed = set()
    seen = {"pid": set(), "launch": set(), "end": 0}
    adverse = []
    repeats = {}
    corroborated = 0
    collection = {}
    previous = "complete"
    for i, (label, row) in enumerate(zip(ids, rows)):
        keys(row, "id state record receipt")
        st = row["state"]
        require(row["id"] == label and st in ("complete", "running", "error", "planned"), "row identity")
        require(previous == "complete" or st == "planned", "out of sequence")
        previous = st
        if st != "complete":
            require(not closed and row["record"] is None and row["receipt"] is None, "false closure")
            if st != "planned":
                allowed.add(label)
            continue
        written.add(label)
        allowed.add(label)
        spec = schedule[i % len(schedule)]
        folder = root / "branches" / label
        require(
            not (root / "branches").is_symlink() and not (root / "receipts").is_symlink(), "parent link"
        )
        directory(folder, {"request.bin", "payload.bin", "record.json", "stderr"})
        rec = parse(read(folder / "record.json", 1 << 20, token(row["record"])))
        rcpt = parse(read(root / "receipts" / (label + ".json"), 65536, token(row["receipt"])))
        keys(rec, "id manifest spec order event_bytes request payload fields stable")
        same([rec["id"], rec["manifest"], rec["spec"]], [label, manifest_sha, spec], "branch binding")
        data = read(folder / "payload.bin", 2 << 20, token(rec["payload"]))
        request = read(folder / "request.bin", 300000, token(rec["request"]))
        log = read(folder / "stderr", 65536)
        if toy:
            order, event_bytes, command = None, 0, ["fixture"]
        else:
            layout, order, event_bytes, command = expected(spec, request, m)
        same([rec["order"], rec["event_bytes"]], [order, event_bytes], "event order")
        bind_fields(rec["fields"], layout, data)
        calculated = branch_hash(m["case"], spec, order, rec["request"], rec["fields"])
        require(calculated == rec["stable"], "stable digest")
        receipt_info(
            rcpt,
            i,
            manifest_sha,
            attempt,
            build,
            calculated,
            log,
            command,
            m["environment"]["cpu"],
            label,
            seen,
        )
        if toy:
            facts = check_toy(data, request)
        else:
            facts = collect(collection, label, spec, data, request, rcpt["status"], scope)
        adverse.extend(label + "/" + f for f in facts)
        if i < len(schedule):
            repeats[spec["key"]] = calculated
        elif repeats[spec["key"]] != calculated:
            adverse.append(label + "/repeat")
        else:
            corroborated += 1
    names = directory(root / "branches", allowed, closed)
    paths = directory(root / "receipts", {n + ".json" for n in allowed}, closed)
    require(written <= names and {n + ".json" for n in written} <= paths, "incomplete receipts")
    if toy:
        require(index["analysis"] is None, "toy analysis")
    elif closed:
        check_analysis(root, index, collection, adverse, scope)
    body = {
        "role": m["role"],
        "index": hexd(raw),
        "manifest": manifest_sha,
        "scheduled": len(ids),
        "receipts": len(written),
        "equal_digest_pairs": corroborated,
        "complete": closed,
    }
    if scope == "inventory":
        body["numerical"] = False
        return (0 if closed else 3), body
    if scope != "engineering":
        return 3, dict(body, reason="reserved, no qualification seal")
    return decide(scope, gate, {}, bool(adverse), not closed), dict(body, violations=adverse)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--scope", choices=SCOPES, required=True, action="append")
    cli.add_argument("--gate", choices=GATES, action="append")
    cli.add_argument("--expect", help="external sha256 of completed index.json")
    args = cli.parse_args(argv)
    if len(args.scope) != 1 or len(args.gate or []) != int(args.scope[0] == "qualification"):
        cli.error("one scope, --gate only and always with qualification")
    if args.expect and not re.fullmatch("[a-f0-9]{64}", args.expect):
        cli.error("invalid SHA-256")
    scope, gate = args.scope[0], (args.gate or [None])[0]
    try:
        try:
            code, result = inspect(args.archive.absolute(), scope, gate, args.expect)
        except Integrity as exc:
            code, result = 4, {"integrity": str(exc)}
        except Exception as exc:  # noqa: BLE001 - CLI boundary maps internal errors to exit 2
            code, result = 2, {"error": type(exc).__name__ + ": " + str(exc)}
        print(json.dumps(dict(result, scope=scope, gate=gate, exit=code), allow_nan=False))
        sys.stdout.flush()
        return code
    except Exception as exc:  # noqa: BLE001 - CLI boundary maps internal errors to exit 2
        print("verifier output error:", type(exc).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
