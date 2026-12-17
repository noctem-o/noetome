"""Read-only v1 verifier. No producer, evaluator or comparator imports."""

import argparse
import json
import math
import os
import re
import stat
import struct
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from . import mapped
from .reconstruct import Integrity, analysis_names, inspect_results, require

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


def regular(path, limit, exact=False):
    try:
        st = path.lstat()
    except FileNotFoundError as exc:
        raise Integrity("missing " + path.name) from exc
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "unsafe file " + path.name)
    require(st.st_size <= limit and (not exact or st.st_size == limit), "length " + path.name)
    return st


def read(path, limit, expected=None, exact=False):
    st = regular(path, limit, exact)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        current = os.fstat(f.fileno())
        require(os.path.samestat(st, current) and current.st_nlink == 1, "changed file")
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


def bind_source(commit, source):
    """Check the archived tree in local Git. No checkout, evaluator or network."""

    def git(*args):
        proc = subprocess.run(
            ["git", "--no-replace-objects", "--no-lazy-fetch", *args],
            capture_output=True,
            check=False,
        )
        require(proc.returncode == 0, "unavailable or invalid source object")
        return proc.stdout

    git("merge-base", "--is-ancestor", PARENT, commit)
    require(git("rev-parse", commit + "^{tree}").strip() == source["tree"].encode(), "tree identity")
    names = git("diff", "--no-ext-diff", "--name-only", "-z", PARENT, commit).split(b"\0")[:-1]
    require(
        names
        and all(x.startswith(b"dynamics/") or x == b"docs/NOETOME-DYN-001B-REPORT.md" for x in names),
        "protected diff",
    )
    files = {}
    fixed = {
        "Makefile",
        "src/core.c",
        "src/core.h",
        "scripts/build.py",
        "scripts/cpu",
        "reference/weights.lock.json",
    }
    for row in git("ls-tree", "-rz", commit).split(b"\0")[:-1]:
        info, path = row.split(b"\t", 1)
        name = path.decode("utf8")
        if name.startswith(("dynamics/", "noetome/")) or name in fixed:
            require(info.startswith((b"100644 blob ", b"100755 blob ")), "source type")
            files[name] = hexd(git("cat-file", "blob", info.split()[-1].decode()))
    same(source["files"], files, "source objects")
    return json.loads(git("cat-file", "blob", PARENT + ":reference/weights.lock.json"))["files"]


def bind_build(build, weights):
    same(build["weights"], {k: v["sha256"] for k, v in weights.items()}, "locked weights")
    require(
        build["promoted"] == "8a3f80010cfa3b72ecbc9a1d6cc1ec2d6ab8a156f8516169b09eb11102120fcf",
        "promoted weights",
    )
    for prefix in ("libc.so", "libm.so", "libmpfr.so", "libgmp.so", "libtorch_cpu.so", "libcrypto.so"):
        require(any(k.startswith(prefix) for k in build["libraries"]), "library " + prefix)
    require(all(re.fullmatch(r"[-\w.+]+", name) for name in build["libraries"]), "library keys")
    strict = [
        "gcc",
        "-O2",
        "-std=c11",
        "-D_POSIX_C_SOURCE=200809L",
        "-Wall",
        "-Wextra",
        "-fno-fast-math",
        "-fno-associative-math",
        "-ffp-contract=off",
        "-fexcess-precision=standard",
        "-frounding-math",
        "-fno-builtin-powf",
        "-fno-builtin-sinf",
        "-fno-builtin-cosf",
        "-fno-builtin-expf",
    ]
    double = ["-fno-builtin-pow", "-fno-builtin-sin", "-fno-builtin-cos", "-fno-builtin-exp"]
    drivers = set()
    for target, record in build["binaries"].items():
        require(type(record["version"]) is str and 0 < len(record["version"]) <= 256, "compiler version")
        drivers.add((record["version"], record["driver_sha256"]))
        if target == "build/fp64.so":
            inputs = {"Makefile", "scripts/build.py", "src/core.c", "src/core.h"}
            cmd = strict + [
                "-DNT_FP64",
                *double,
                "-Werror",
                "-fPIC",
                "-shared",
                "src/core.c",
                "-o",
                target,
                "-lm",
            ]
        else:
            mp = target == "build/dyn-mpfr"
            path = "dynamics/mpfr.c" if mp else "dynamics/tangent.c"
            inputs = {"dynamics/Makefile", "scripts/build.py", "dynamics/guard.h", path}
            cmd = strict[:6] + ["-Werror"] + strict[6:] + double + [path, "-o", target]
            cmd += (["-lmpfr", "-lgmp"] if mp else []) + ["-lcrypto", "-lm"]
        same(record["command"], cmd, "arithmetic profile")
        require(set(record["inputs"]) == inputs, "incomplete build inputs")
    require(len(drivers) == 1, "compiler conflict")


def bind_runtime(build, source_files):
    # The source file set is checked against the archived Git tree. An older
    # recording does not acquire runtime coverage just by using a newer reader.
    fields = "binaries weights promoted libraries python"
    if "dynamics/provenance.py" not in source_files:
        keys(build, fields)
        return
    keys(build, fields + " runtime")
    runtime = build["runtime"]
    keys(runtime, "schema extensions images")
    require(runtime["schema"] == "noetome.dyn.maps.v1", "runtime version")
    modules = runtime["extensions"]
    keys(modules, "math torch._C numpy._core._multiarray_umath numpy.linalg._umath_linalg")
    images = runtime["images"]
    require(type(images) is dict and 7 <= len(images) <= 32, "runtime count")
    for role, name in modules.items():
        stem = role.rsplit(".", 1)[-1]
        require(
            type(name) is str
            and name in images
            and re.fullmatch(re.escape(stem) + r"(?:\.[-\w]+)*\.so", name),
            "extension binding",
        )
    require(
        {"libm.so.6", "libtorch_cpu.so"} <= images.keys()
        and any(name.startswith("liblapack.so") for name in images),
        "required runtime images",
    )
    for name, digest in images.items():
        if name not in modules.values():
            require(
                re.fullmatch(
                    r"lib(m|blas|cblas|lapack|openblas|gfortran|quadmath|gomp|omp|iomp5|torch|"
                    r"torch_cpu|torch_python|torch_global_deps|c10|cuda|cudart|cusolver)\.so(\.[0-9]+)*",
                    name,
                ),
                "runtime image name",
            )
        require(build["libraries"].get(name) == token(digest), "runtime image binding")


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
    require(type(build) is dict and type(build.get("libraries")) is dict, "library inventory")
    bind_runtime(build, source["files"])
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
    require(env["machine"] == "x86_64", "host architecture")
    bind_build(build, bind_source(source["commit"], source))
    return list(calls())


def child_controls(spec, status):
    path = spec["path"]
    details = status["detail"]
    require(len(details) == {"N": 15, "A": 3, "B": 6, "C": 8}[path], "status arity")
    bad = []

    def check_fp(triple):
        mode, mxcsr, flags = triple
        # x86-64 glibc. fegetround reads x87, fetestexcept reports x87 OR SSE.
        # MXCSR.DE (bit 1) is outside FE_ALL_EXCEPT and can remain sticky.
        require(
            mode in (0, 0x400, 0x800, 0xC00) and 0 <= mxcsr <= 0xFFFF and not flags & ~0x3D,
            "FP representation",
        )
        require(not (mxcsr & 0x3D & ~flags), "MXCSR exception missing from combined flags")
        if mode or mxcsr & 0xFFC0 != 0x1F80 or flags & 0x0D:
            bad.append("FP-policy")

    check_fp(status["entry"])
    check_fp(status["exit"])
    if status["entry"][2]:
        bad.append("uncleared")
    if path == "N":
        require(details[0] == 253680 and min(details[13:]) > 0, "native receipt")
        for j in (1, 4, 7, 10):
            check_fp(details[j : j + 3])
        for offset, call in ((3, "plain"), (9, "full")):
            if details[offset]:
                bad.append("uncleared-" + call)
    elif path == "A":
        require(details == [44, 16, 3440], "reconstruction counts")
    elif path == "B":
        require(
            details[:4] == [3, 6, 1, 1] and details[4:] in ([1, 0], [2, 1]),
            "transform status",
        )
    else:
        active = int(spec["sign"] != 0)
        require(details[:3] == [spec["p"], active, active] and min(details[4:]) > 0, "MPFR activity")
        require(not details[3] & ~0x3F, "undefined MPFR flags")
        if details[3] & ~8:
            bad.append("MPFR-status")
    return bad


def body_bytes():
    seeds = [int(i == 5) for i in range(64)] + [0.125, -0.125] * 32 + [0] * 64
    return struct.pack("<4i256d", 1, 17, 91, 17, *seeds, *([0.125, 0.125, -0.125, -0.125] * 16))


def separate(fields, data):
    pos = 0
    result = {}
    for name, _, shape, _ in fields:
        end = pos + math.prod(shape) * 8
        value = data[pos:end]
        if name == "shift" or name.endswith(("/attention.scores", "/attention.probabilities")):
            for slot in range(160):
                start = slot * 32 + 8 * (slot // 40 + 1)
                require(not any(value[start : (slot + 1) * 32]), "masked sign or value")
        result[name] = value
        pos = end
    return result


def push_controls(groups):
    """Completed A/B calls are evidence even if the run never reaches analysis."""
    bad = []
    if any(v != 0 for (v,) in struct.iter_unpack("<d", groups["before"])):
        bad.append("before")
    directions = body_bytes()
    for i, label in enumerate(LABELS):
        prefix = f"push/{label}/"
        logits = struct.unpack_from("<512d", groups[prefix + "logits"], -512 * 8)
        slope = struct.unpack_from("<d", groups["slope"], i * 8)[0]
        if slope != logits[7] - logits[19]:
            bad.append("slope/" + label)
        after = struct.unpack_from("<64d", groups["after"], i * 64 * 8)
        requested = struct.unpack_from("<64d", directions, 16 + i * 64 * 8)
        pre = struct.unpack_from("<64d", groups[prefix + "residual.pre"], 3 * 5 * 64 * 8)
        if not after == requested == pre:
            bad.append("write/" + label)
        # These are copies at the cut. The intervening addition is an arithmetic check above.
        row = slice(i * 512, (i + 1) * 512)
        if groups["before"][row] != groups[prefix + "embedding"][-512:]:
            bad.append("before-copy/" + label)
        if groups["after"][row] != groups[prefix + "residual.pre"][960 * 8 : 1024 * 8]:
            bad.append("after-copy/" + label)
        if "pull" in groups:  # B has a second, independently indexed insertion.
            for site in SITES:
                a, b = groups[prefix + site], groups[f"conditional/{label}/{site}"]
                # Numeric equality, including either sign of zero. Padding is checked separately.
                if a != b and any(
                    x != y
                    for x, y in zip(
                        struct.iter_unpack("<d", a), struct.iter_unpack("<d", b), strict=True
                    )
                ):
                    bad.append("conditional/" + label)
                    break
    return bad


def residual_joins(embedding, pre, post, stride, edited):
    """Compare stored copies including zero signs, without decoding FP64 or DYO1."""
    width = 64 * stride
    bad = []
    for t in range(4):
        row = 5 * t * width
        copied = not (edited and t == 3)
        if copied and embedding[t * width : (t + 1) * width] != pre[row : row + width]:
            bad.append(f"embedding-pre/{t}")
        for layer in range(4):
            start = row + layer * width
            end = start + width
            if post[start:end] != pre[end : end + width]:
                bad.append(f"post-pre/{t}/{layer}")
    return bad


def check_fp_rows(fields, packet):
    groups = separate(fields, packet)
    issues = push_controls(groups) if "slope" in groups else []
    if "plain" in groups and groups["plain"] != groups["primal/logits"]:
        issues.append("plain")
    for name, data in groups.items():
        if name.endswith("/residual.attention"):
            require(
                data == groups[name.removesuffix("residual.attention") + "ffn.rms.input"],
                "duplicate boundary",
            )
        if name.endswith("/residual.pre"):
            role = name.removesuffix("/residual.pre")
            joins = residual_joins(
                groups[role + "/embedding"], data, groups[role + "/residual.post"], 8, role != "primal"
            )
            issues.extend(role + "/" + failure for failure in joins)
        if name.startswith(("push/", "conditional/")):
            earlier = len(data) * 3 // 4
            if "/zero/" in name or name.endswith("/embedding"):
                earlier = len(data)
            if any(x != 0.0 for (x,) in struct.iter_unpack("<d", data[:earlier])):
                issues.append("zero-or-cone/" + name)
    if any(not math.isfinite(x) for (x,) in struct.iter_unpack("<d", packet)):
        issues.append("nonfinite")
    return groups, issues


def check_c(spec, request, data, anchor, sign_changes=None):
    check_endpoint_request(request, spec)
    bits = spec["p"]
    stride = 9 + bits // 8
    full = 11 + 29680 * stride
    values = decode_frame(data[:full], bits, 3, 29680)
    semantic = []
    pos = 11
    skip = None
    boundaries = {}
    for i in range(22):
        width = math.prod(axes(i)[1][1:]) if i not in (8, 9) else None
        extent = (4 * width if width else 5 * 8 * 10) * stride
        end = pos + extent
        if i in (0, 1, 19):
            boundaries[i] = data[pos:end]
        if i == 12:
            skip = data[pos:end]
        if i == 13:
            require(skip == data[pos:end], "MPFR duplicate boundary")
        if anchor is not None:
            prior = end if i == 0 else pos + (width * 3 if width else 5 * 8 * 6) * stride
            if data[pos:prior] != anchor[pos:prior]:
                semantic.append(f"prefix/{i}")
        pos = end
    require(pos == full, "causal domain")
    semantic.extend(
        residual_joins(boundaries[0], boundaries[1], boundaries[19], stride, anchor is not None)
    )
    if anchor is None:
        require(len(data) == full and not spec["sign"], "anchor extent")
        return semantic
    cut = 11 + 64 * stride
    u = data[full : full + cut]
    v = data[full + cut :]
    before = decode_frame(u, bits, 4, 64)
    after = decode_frame(v, bits, 5, 64)
    offset = 11 + (4 + 3 * 5) * 64 * stride
    require(
        u[11:] == anchor[offset : offset + 64 * stride]
        and v[11:] == data[offset : offset + 64 * stride],
        "before/after association",
    )
    dose = decode_frame(request, bits, 1, 64)
    for j, ((a, r), (b, s), (d, t)) in enumerate(zip(before, after, dose, strict=True)):
        k = min(r, s, t)
        if (b << (s - k)) - (a << (r - k)) != d << (t - k):
            semantic.append(f"realised-dose/{j}")
    if spec["direction"] == "zero" and data[:full] != anchor[:full]:
        baseline = decode_frame(anchor[:full], bits, 3, 29680)
        if values != baseline:
            semantic.append("active-zero")
        # Draft §3 specifies numerical equality for an active addition. Retain
        # sign-only changes as observations even alongside a numerical failure.
        if sign_changes is not None:
            for i, (x, y) in enumerate(zip(values, baseline, strict=True)):
                off = 11 + i * stride
                if x[0] == y[0] == 0 and data[off] != anchor[off]:
                    sign_changes.append(i)
    return semantic


def libm_profile(libraries):
    """Only matching executable libm images permit bitwise transcendental replay."""
    recorded = libraries.get("libm.so.6")
    current = None
    try:
        candidates = [
            image
            for image in mapped.executable_images()
            if re.fullmatch(r"libm(?:-[0-9.]+)?\.so(?:\.[0-9]+)*", image.path.name)
        ]
        if len(candidates) == 1 and candidates[0].path.name == "libm.so.6":
            current = mapped.digest(candidates[0], 64 << 20)
    except (OSError, ValueError, OverflowError):
        # No usable host identity. Other engineering evidence is still checkable.
        pass
    status = (
        "unavailable" if not current or not recorded else "match" if current == recorded else "mismatch"
    )
    return {"recorded": recorded, "mapped": current, "status": status, "checked": [], "blocked": []}


def coefficient_checks(traces, *, transcendentals):
    """Keep ordered RMS and final factors checkable even without a matching libm."""
    tape = traces["N"]
    extra = traces["A"]
    issues = []

    def vectors(name, n):
        return struct.iter_unpack(f"<{n}d", tape["primal/" + name])

    def reciprocal(row):
        total = 0.0
        for a in row:
            total += a * a
        return 1.0 / math.sqrt(total / 64 + 1e-5)

    def check(name, items):
        if b"".join(struct.pack("<d", v) for v in items) != extra[name]:
            issues.append(name)

    check(
        "radius_inverse",
        (
            reciprocal(row)
            for pair in zip(vectors("residual.pre", 64), vectors("ffn.rms.input", 64), strict=True)
            for row in pair
        ),
    )
    check("final_inverse", (reciprocal(row[-64:]) for row in vectors("residual.post", 320)))
    if not transcendentals:
        return issues
    angles = [t * (1 / math.pow(10000.0, j / 4.0)) for t in range(4) for j in range(4)]
    check("phase", (fn(a) for a in angles for fn in (math.cos, math.sin)))
    try:
        check("sigmoid", (1.0 / (1.0 + math.exp(-a)) for (a,) in vectors("ffn.w1", 1)))
    except OverflowError:
        issues.append("gate-overflow")
    return issues


def collect(collection, label, spec, data, request, status, scope, replay=None, zero_signs=None):
    batch = collection.setdefault(label[0], {})
    key, path = spec["key"], spec["path"]
    bad = child_controls(spec, status)
    if path == "C":
        anchor = batch[f"C{spec['p']}"] if spec["sign"] else None
        changes = []
        bad += check_c(spec, request, data, anchor, changes)
        if changes and zero_signs is not None:
            zero_signs[label] = {"count": len(changes), "first": changes[0]}
        batch[key] = data
    else:
        body = body_bytes()
        if path == "N":
            require(request == body[:16], "IDs")
            batch["native"] = data
        elif path == "A":
            n = batch.pop("native")
            packet = b"DYA1f64\0" + bytes.fromhex(events()[0]) + sha256(n).digest() + body + n
            require(request == packet, "trace authentication")
        else:
            require(request == body, "B control")
        batch[key], issues = check_fp_rows(expected(spec, request, None)[0], data)
        bad += issues
        if path == "A" and scope == "engineering":
            matched = replay["status"] == "match"
            replay["checked" if matched else "blocked"].extend([label + "/phase", label + "/sigmoid"])
            bad += coefficient_checks(batch, transcendentals=matched)
    return bad


def check_analysis(root, index, collection, adverse, scope):
    reports = inspect_results(
        root / "analysis",
        index["analysis"],
        collection,
        SITES,
        axes,
        scope == "engineering",
        read,
        canon,
        parse,
    )
    for name, violations in reports.items():
        adverse.extend(name + "/" + violation for violation in violations)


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


def present(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def unpublished(root, names):
    # Partial writes have no trustworthy contents yet. Enforce the producer's
    # closed namespace, types, link count and maximum size without parsing.
    if ".next" in names:
        regular(root / ".next", 1 << 20)
    if "analysis" in names:
        analysis = root / "analysis"
        for name in directory(analysis, analysis_names(), complete=False):
            regular(analysis / name, 128 * 1024**2)


def unfinished(root, ident):
    # A crash may leave a partial file or even a durable record pending
    # publication. It never turns an unfinished row into repeat evidence.
    branch = root / "branches" / ident
    if present(branch):
        files = directory(branch, {"payload.bin", "request.bin", "record.json", "stderr"}, False)
        for name in files:
            read(branch / name, 2 << 20)
    receipt = root / "receipts" / (ident + ".json")
    if present(receipt):
        read(receipt, 65536)


def inspect(root, scope, gate=None, expect=None):
    # Walk ancestors first. Do not query a descendant through an unchecked link.
    for part in (*reversed(root.parents), root):
        require(not part.is_symlink(), "unsafe root")
    if not present(root):
        raise FileNotFoundError("archive root")
    require(root.is_dir(), "unsafe root")
    if not present(root / "index.json"):
        require(expect is None, "missing pinned index")
        # Possible crash before publishing the initial plan.
        names = directory(root, {"branches", "receipts", "manifest.json", ".next"}, False)
        for subdir in names & {"branches", "receipts"}:
            directory(root / subdir, set())
        if "manifest.json" in names:
            regular(root / "manifest.json", 2 << 20)
        unpublished(root, names)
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
    contents = directory(root, top if closed or toy else top | {"analysis", ".next"}, closed)
    if not closed:
        unpublished(root, contents)
    written = set()
    allowed = set()
    seen = {"pid": set(), "launch": set(), "end": 0}
    adverse = []
    repeats = {}
    corroborated = 0
    collection = {}
    replay = None
    zero_signs = {}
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
                require(st != "error" or index["state"] == "interrupted", "unreported child failure")
                unfinished(root, label)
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
            if spec["path"] == "A" and scope == "engineering" and replay is None:
                replay = libm_profile(m["build"]["libraries"])
            facts = collect(
                collection, label, spec, data, request, rcpt["status"], scope, replay, zero_signs
            )
            durations = {"C": 3, "N": 2}.get(spec["path"])
            if spec["path"] == "C":
                require(
                    rcpt["start_ns"] <= rcpt["status"]["detail"][4] <= rcpt["end_ns"], "C start time"
                )
            if durations:
                require(
                    sum(rcpt["status"]["detail"][-durations:]) <= rcpt["elapsed_ns"], "child durations"
                )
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
    elif "analysis" in contents:
        require(len(written) == len(ids), "premature analysis")
    body = {
        "role": m["role"],
        "index": hexd(raw),
        "manifest": manifest_sha,
        "scheduled": len(ids),
        "receipts": len(written),
        "equal_digest_pairs": corroborated,
        "complete": closed,
        "prerequisites": {},
        "reason": None if closed else index["reason"] or "incomplete",
    }
    if not toy:
        body["runtime_inventory"] = m["build"].get("runtime", {}).get("schema", "linked-only")
    if scope == "inventory":
        body["numerical"] = False
        return (0 if closed else 3), body
    if scope != "engineering":
        parent = GATES[gate] if scope == "qualification" else NEEDS[scope]
        while parent:
            body["prerequisites"][parent] = "unsealed"
            parent = GATES[parent]
        return 3, dict(body, reason="reserved, no qualification seal")
    if not toy:
        body["active_zero_sign_changes"] = zero_signs
    blocked = replay is not None and bool(replay["blocked"])
    if replay is not None:
        body["libm"] = replay
    if blocked and closed:
        body["reason"] = "bitwise transcendental replay blocked by libm " + replay["status"]
    body["numerical"] = closed and not blocked
    body["reconstructed_executions"] = 2 if closed and not toy else 0
    if adverse:
        body["reason"] = "measured engineering contradiction"
    return decide(scope, gate, {}, bool(adverse), not closed or blocked), dict(body, violations=adverse)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--scope", choices=SCOPES, required=True, action="append")
    cli.add_argument("--gate", choices=GATES, action="append")
    cli.add_argument("--expect", action="append", help="external sha256 of completed index.json")
    args = cli.parse_args(argv)
    if len(args.scope) != 1 or len(args.gate or []) != int(args.scope[0] == "qualification"):
        cli.error("one scope, --gate only and always with qualification")
    if args.expect and (len(args.expect) != 1 or not re.fullmatch("[a-f0-9]{64}", args.expect[0])):
        cli.error("invalid SHA-256")
    scope, gate = args.scope[0], (args.gate or [None])[0]
    try:
        try:
            code, result = inspect(args.archive.absolute(), scope, gate, (args.expect or [None])[0])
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
