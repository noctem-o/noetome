"""Verifier-only reconstruction. Standard library, no producer or evaluation code.

Decode the derived byte stream against independently computed exact values.
Number coordinates via a physical walk, then scatter into site order. Rebuild
binary64 via its fields. This module receives original, verified payloads.
"""

import struct
from collections import defaultdict

TOTAL = 29680
SEEDS = ("e5", "alternating", "zero")
READOUTS = ("post5.last", "logits.last", "margin.last")


class Integrity(Exception):
    """Contradiction or damage in a declared artifact."""


def require(condition, why):
    if not condition:
        raise Integrity(why)


def coordinates(sites, axes):
    # Generate the actual physical walk, including both skip appearances.
    addresses = {}

    def arrive(i, index):
        addresses[i, index] = len(addresses)

    for t in range(4):
        for j in range(64):
            arrive(0, (t, j))
        for layer in range(5):
            for i in range(1, 20):
                if i in (9, 10):
                    continue
                if i == 8:
                    for h in range(8):
                        for site in (8, 9, 10):
                            for j in range(8 if site == 10 else t + 1):
                                arrive(site, (t, layer, h, j))
                elif i in (3, 4, 5, 6, 7):
                    for j in range(64 if i in (3, 6) else 32):
                        arrive(i, (t, layer, *divmod(j, 8)))
                else:
                    for j in range(axes(i)[1][-1]):
                        arrive(i, (t, layer, j))
        for j in range(64):
            arrive(20, (t, j))
        for j in range(512):
            arrive(21, (t, j))
    require(len(addresses) == TOTAL, "physical count")
    cells = defaultdict(list)
    table = []
    order = [None] * TOTAL
    for i, coord in sorted(addresses):
        name = sites[i]
        ordinal = len(table)
        tick = addresses[i, coord]
        order[tick] = ordinal
        table.append([name, list(coord), tick])
        cells[name + ("." + str(coord[1]) if 1 <= i <= 19 else "")].append(ordinal)
    cells["all"] = order
    cells["post5.last"] = cells["residual.post.4"][-64:]
    cells["logits.last"] = cells["logits"][-512:]
    cells["margin.last"] = [TOTAL]
    table.append(["margin.last", [], TOTAL])
    return table, cells


def expected_vectors():
    names = {}
    for pair in ("AB", "AC", "BC"):
        for case in ("primal", *SEEDS):
            names[pair + "-" + case] = TOTAL + 1
    for label in SEEDS:
        names["conditional-" + label] = TOTAL + 1
        if label != "zero":
            names["noise-" + label] = TOTAL + 1
            names["shape-" + label] = TOTAL + 1
        for bits in (160, 256, 384):
            if bits < 384:
                names[f"gap-C{bits}"] = TOTAL + 1
            for k in [8] if label == "zero" else range(9):
                suffix = f"{bits}-{label}-{k}"
                names["D" + suffix] = TOTAL + 1
                if bits < 384:
                    names["gap-D" + suffix] = TOTAL + 1
                if k and label != "zero":
                    names["step-D" + suffix] = TOTAL + 1
                for sign in "mp":
                    field = "C" + suffix + sign
                    names["inc-" + field] = TOTAL + 1
                    if bits < 384:
                        names["gap-" + field] = TOTAL + 1
                        names["gap-inc-" + field] = TOTAL + 1
                    if bits == 384 and label != "zero":
                        for method in ("A", "B"):
                            for role in ("pred", "res"):
                                names[f"{role}-{method}-{label}-{k}{sign}"] = 577
    return names


def check_vector(data, count, claim=None, unit=0):
    """Reject other encodings of the same value, surplus bytes and rounded results."""
    i = 0
    if claim is not None:
        require(len(claim) == count, "derived length")
    for j in range(count):
        require(i + 2 <= len(data), "derived count")
        n = int.from_bytes(data[i : i + 2], "little", signed=True)
        i += 2
        if n == 0:
            require(claim is None or claim[j] == 0, "derived zero")
            continue
        end = i + 4 + abs(n)
        require(
            abs(n) <= 17000 and end <= len(data) and data[i + 4] & 1 and data[end - 1],
            "odd minimal magnitude",
        )
        power = int.from_bytes(data[i : i + 4], "little", signed=True)
        require(-140000 <= power <= 140000, "derived exponent")
        if claim is not None:
            require(power >= -unit, "derived lattice")
            integer = int.from_bytes(data[i + 4 : end], "little")
            require(
                ((-integer if n < 0 else integer) << (power + unit)) == claim[j], "signed derived value"
            )
        i = end
    require(i == len(data), "surplus derived bytes")


def binary(word, unit):
    e = (word >> 52) & 2047
    require(e != 2047, "nonfinite in a completed arithmetic report")
    m = word & ((1 << 52) - 1)
    if e:
        m += 1 << 52
    return (-m if word >> 63 else m) << (max(1, e) - 1075 + unit)


def literal(value, bits):
    if value == 0:
        return "0"
    factor = abs(value) & -abs(value)
    return format(value // factor, "x") + "@" + str(factor.bit_length() - 1 - bits)


def statistics(residual, reference, order, bits):
    """Losses from the verified signed differences. Strict comparisons retain first ties."""
    seen = [i for i in order if residual[i]]
    abs_winner = max(seen, key=lambda i: abs(residual[i]), default=order[0])
    mix_winner = seen[0] if seen else order[0]
    one = 2**bits
    for i in seen[1:]:
        if abs(residual[i]) * (one + abs(reference[mix_winner])) > abs(residual[mix_winner]) * (
            one + abs(reference[i])
        ):
            mix_winner = i
    return [
        len(order),
        len(seen),
        seen[0] if seen else None,
        abs_winner,
        literal(residual[abs_winner], bits),
        mix_winner,
        literal(residual[mix_winner], bits),
        literal(one + abs(reference[mix_winner]), bits),
        literal(sum(residual[i] ** 2 for i in seen), bits * 2),
        sum(residual[i] == -reference[i] for i in seen),
    ]


def mask(d6, d7, d8, n):
    excess = d8 - 8 * n
    slow = excess * 16 <= d7
    long = excess * 256 <= d6
    return (1 if slow else 0) | (2 if long else 0)


def flatten(raw, causal=False):
    if not causal:
        return raw
    return b"".join(raw[j * 32 : j * 32 + 8 * (j // 40 + 1)] for j in range(160))


def report_template():
    return {
        "margins": {},
        "counts": {},
        "mass": {},
        "loss": {},
        "dual": {},
        "writes": {"A": 0, "B": 0, "C": 0},
        "taylor": {},
        "pairs": {},
        "shape": {},
        "rates": {},
        "violations": [],
        "unresolved": ["limits", "precision", "step", "sign", "rate", "qualification"],
    }


def read_c(data, bits, unit):
    stride = bits // 8 + 9
    result = []
    for i in range(11, 11 + stride * TOTAL, stride):
        z = int.from_bytes(data[i + 9 : i + stride], "little")
        exponent = int.from_bytes(data[i + 1 : i + 9], "little", signed=True)
        result.append((-z if data[i] else z) << (unit + exponent))
    return result + [result[-512 + 7] - result[-512 + 19]]


def product_sum(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def subtract(lhs, rhs):
    require(len(lhs) == len(rhs), "arithmetic domain")
    return list(map(int.__sub__, lhs, rhs))


def lattice(batch):
    # Size check before constructing potentially very wide exact integers.
    ceiling = 1024
    floor = -1074
    for key, data in batch.items():
        if key.startswith("C"):
            p = int(key[1:4])
            stride = p // 8 + 9
            exps = [struct.unpack_from("<q", data, 12 + j * stride)[0] for j in range(TOTAL)]
            ceiling = max(ceiling, max(exps) + 384)
            floor = min(floor, min(exps))
    if (ceiling - floor + 48) * 300 * (TOTAL + 1) > (64 << 30):
        raise MemoryError("exact working set")
    return -floor + 64


class Rebuild:
    def __init__(self, batch, sites, addresses, groups, confirm):
        self.batch = batch
        self.sites = sites
        self.table = addresses
        self.groups = groups
        self.confirm = confirm
        self.bits = lattice(batch)
        self.one = 1 << self.bits
        self.report = report_template()
        self.fixed = [
            n
            for n, (name, indices, _) in enumerate(addresses)
            if indices and (indices[0] != 3 or name == "embedding")
        ]
        self.rows = []
        for t in range(4):
            for l in range(5):
                ix = groups[f"attention.probabilities.{l}"]
                start = 4 * t * (t + 1)
                self.rows.extend([ix[start + h * (t + 1) : start + (h + 1) * (t + 1)] for h in range(8)])

    def encode(self, v):
        return literal(v, self.bits)

    def demand(self, truth, msg):
        if not truth:
            self.report["violations"].append(msg)

    def describe(self, key, values, base=False, fp=False, shift=None):
        self.report["margins"][key] = self.encode(values[-1])
        sub = sum(0 < abs(x) < self.one >> 1022 for x in values[:-1]) if fp else None
        self.report["counts"][key] = [TOTAL, sum(v == 0 for v in values[:-1]), sub]
        mass = []
        for j, row in enumerate(self.rows):
            entries = [values[i] for i in row]
            deviation = sum(entries) - (self.one if base else 0)
            data = [self.encode(deviation), self.encode(sum(abs(x) for x in entries))]
            if shift is not None:
                push = shift[4 * j : 4 * j + len(row)]
                data.append(self.encode(max(map(abs, push))))
                data.append(literal(max(abs(x * deviation) for x in entries), 2 * self.bits))
            mass.append(data)
        self.report["mass"][key] = mass

    def contrast(self, key, lhs, rhs):
        errors = subtract(lhs, rhs)
        self.confirm(key, errors, self.bits)
        self.report["loss"][key] = {
            scope: statistics(errors, rhs, order, self.bits) for scope, order in self.groups.items()
        }
        return errors

    def unpack_fp(self, key, kind):
        arrays = self.batch[key]
        words = b"".join(
            flatten(arrays[kind + "/" + name], i in (8, 9)) for i, name in enumerate(self.sites)
        )
        x = [binary(b, self.bits) for (b,) in struct.iter_unpack("<Q", words)]
        y, z = (
            struct.unpack_from("<d", words, len(words) - 8 * 505)[0],
            struct.unpack_from("<d", words, len(words) - 8 * 493)[0],
        )
        margin = struct.unpack("<Q", struct.pack("<d", y - z))[0]
        return x + [binary(margin, self.bits)]

    def floating(self):
        result = {}
        for method in ("B", "A"):
            raw = self.batch[method]
            base = self.unpack_fp("N" if method == "A" else method, "primal")
            shift = [binary(b, self.bits) for (b,) in struct.iter_unpack("<Q", raw["shift"])]
            self.describe(method, base, True, True, shift)
            result[method, "primal"] = base
            self.demand(
                all(x == 0 for (x,) in struct.iter_unpack("<d", raw["before"])), method + "-before"
            )
            for j, name in enumerate(SEEDS):
                key = method + "-" + name
                values = self.unpack_fp(method, "push/" + name)
                slope = binary(struct.unpack_from("<Q", raw["slope"], 8 * j)[0], self.bits)
                self.demand(values[-1] == slope, method + "-slope-" + name)
                values[-1] = slope
                self.describe(key, values, fp=True)
                self.demand(all(values[i] == 0 for i in self.fixed), method + "-causal-" + name)
                if j == 2:
                    self.demand(all(v == 0 for v in values), method + "-null")
                wanted = [int(k == 5) if j == 0 else (-1) ** k / 8 if j == 1 else 0 for k in range(64)]
                pre = [values[i] for i in self.groups["residual.pre.0"][-64:]]
                actual = struct.unpack_from("<64d", raw["after"], 512 * j)
                self.demand(
                    list(actual) == wanted and pre == [int(v * 8) * (self.one >> 3) for v in wanted],
                    method + "-write-" + name,
                )
                self.report["writes"][method] += 1
                if method == "B":
                    other = self.unpack_fp("B", "conditional/" + name)
                    self.describe("conditional-" + name, other, fp=True)
                    self.contrast("conditional-" + name, values, other)
                    self.demand(other == values, "conditional-" + name)
                result[method, name] = values
        gradients = [binary(b, self.bits) for (b,) in struct.iter_unpack("<Q", self.batch["B"]["pull"])]
        for method in "AB":
            for j, name in enumerate(SEEDS):
                x = result[method, name]
                items = []
                for l in range(6):
                    grad = gradients[l * 256 : (l + 1) * 256]
                    rhs = [grad[197], product_sum(grad[192:], [1, -1] * 32) // 8, 0][j]
                    if l == 5:
                        lhs = x[-1]
                    else:
                        post = [x[i] for i in self.groups[f"residual.post.{l}"][-64:]]
                        lhs = product_sum(post, [1, 1, -1, -1] * 16) // 8
                    items.append(
                        [
                            self.encode(lhs),
                            self.encode(rhs),
                            self.encode(lhs - rhs),
                            self.encode(self.one + abs(rhs)),
                        ]
                    )
                self.report["dual"][method + "-" + name] = items
        return result

    def precision(self):
        anchors = {p: read_c(self.batch[f"C{p}"], p, self.bits) for p in (160, 256, 384)}
        for p, x in anchors.items():
            self.describe(f"C{p}", x, base=True)
        for a, b in [(256, 384), (160, 256)]:
            self.contrast(f"gap-C{a}", anchors[a], anchors[b])
        return anchors

    def endpoints(self, p, base, label, j, k):
        pair = []
        for side in ("m", "p"):
            key = f"C{p}-{label}-{k}{side}"
            blob = self.batch[key]
            sample = read_c(blob, p, self.bits)
            self.describe(key, sample, base=True)
            increment = subtract(sample, base)
            self.confirm("inc-" + key, increment, self.bits)
            self.demand(all(increment[i] == 0 for i in self.fixed), key + "-causal")
            if j == 2:
                self.demand(sample == base, key + "-null")
            h = self.one >> (8 + 4 * k)
            sign = 1 if side == "p" else -1
            expected = (
                [0] * 5 + [sign * h] + [0] * 58
                if j == 0
                else [sign * h // 8, -sign * h // 8] * 32
                if j == 1
                else [0] * 64
            )
            written = [increment[idx] for idx in self.groups["residual.pre.0"][-64:]]
            self.demand(expected == written, key + "-edit")
            self.report["writes"]["C"] += 1
            pair.extend([sample, increment])
        central = [(b - a) * 2 ** (7 + 4 * k) for a, b in zip(pair[0], pair[2], strict=True)]
        field = f"D{p}-{label}-{k}"
        self.confirm(field, central, self.bits)
        self.describe(field, central)
        return [*pair, central]

    def one_sided(self, fp, direction, k, pair, delta):
        for side, idx in (("m", 1), ("p", 3)):
            for method in "AB":
                prediction = []
                error = []
                diagnostics = []
                for cell in READOUTS:
                    r2 = n2 = 0
                    for i in self.groups[cell]:
                        slope = fp[method, direction][i]
                        line = (slope if idx == 3 else -slope) // (1 << (8 + 4 * k))
                        residual = pair[idx][i] - line
                        r2 += residual * residual
                        n2 += (delta[idx][i] * 2) ** 2
                        prediction.append(line)
                        error.append(residual)
                    diagnostics.append([literal(r2, self.bits * 2), literal(n2, self.bits * 2)])
                tag = f"{method}-{direction}-{k}{side}"
                self.confirm("pred-" + tag, prediction, self.bits)
                self.confirm("res-" + tag, error, self.bits)
                self.report["taylor"][tag] = diagnostics
                if k < 5:
                    self.report["pairs"].setdefault(f"{method}-{direction}-{side}", []).append(
                        [tag, f"{method}-{direction}-{k + 1}{side}"]
                    )

    def grid(self, fp, bases):
        for j, label in enumerate(SEEDS):
            prior = {}
            steps = {}
            noise = [0] * (TOTAL + 1)
            for k in range(8 if j == 2 else 0, 9):
                results = {p: self.endpoints(p, x, label, j, k) for p, x in bases.items()}
                for p, target in ((160, 256), (256, 384)):
                    tags = [f"C{p}-{label}-{k}{side}" for side in "mp"]
                    keys = [tags[0], "inc-" + tags[0], tags[1], "inc-" + tags[1], f"D{p}-{label}-{k}"]
                    change = [
                        self.contrast("gap-" + name, a, b)
                        for name, a, b in zip(keys, results[p], results[target], strict=True)
                    ]
                    if p == 256 and j != 2:
                        if k >= 6:
                            noise = [max(v, abs(x)) for v, x in zip(noise, change[-1], strict=True)]
                        self.one_sided(fp, label, k, results[384], change)
                if j != 2:
                    for p, arrays in results.items():
                        central = arrays[-1]
                        if k:
                            tag = f"D{p}-{label}-{k}"
                            d = self.contrast("step-" + tag, prior[p], central)
                            steps[p, k] = d
                            if k > 1:
                                last = steps[p, k - 1]
                                growth = sum(abs(d[i]) > abs(last[i]) for i in range(TOTAL + 1))
                                opposite = sum(a * b < 0 for a, b in zip(last, d, strict=True))
                                self.report["rates"][tag] = [
                                    "step-" + tag,
                                    f"step-D{p}-{label}-{k - 1}",
                                    sum(not x for x in last),
                                    growth,
                                    opposite,
                                ]
                        prior[p] = central
            self.pairwise(fp, label, results[384][-1])
            if j == 2:
                continue
            masks = [
                mask(abs(x), abs(y), abs(z), n)
                for x, y, z, n in zip(steps[384, 6], steps[384, 7], steps[384, 8], noise, strict=True)
            ]
            self.confirm("noise-" + label, noise, self.bits)
            self.confirm("shape-" + label, masks, 0)
            self.report["shape"][label] = [sum(a == v for a in masks) for v in range(4)]

    def pairwise(self, fp, label, reference):
        for side in "AB":
            self.contrast(side + "C-" + label, fp[side, label], reference)
        self.contrast("AB-" + label, fp["A", label], fp["B", label])

    def recompute(self):
        fp = self.floating()
        bases = self.precision()
        self.pairwise(fp, "primal", bases[384])
        self.grid(fp, bases)
        self.report["violations"].sort()
        return self.report


def coverage(report, cells, groups):
    """Inventory checks table coverage, without grading any value."""
    require(type(report) is dict and report.keys() == report_template().keys(), "summary sections")
    loss_keys = {
        k for k in cells if k.startswith(("AB-", "AC-", "BC-", "gap-", "step-", "conditional-"))
    }
    require(type(report["loss"]) is dict and report["loss"].keys() == loss_keys, "loss coverage")
    for row in report["loss"].values():
        require(type(row) is dict and row.keys() == groups.keys(), "cell coverage")
        for name, values in row.items():
            require(
                type(values) is list
                and len(values) == 10
                and type(values[0]) is int
                and values[0] == len(groups[name]),
                "loss extent",
            )
    for name, count in {
        "margins": 185,
        "counts": 185,
        "mass": 185,
        "dual": 6,
        "shape": 2,
        "writes": 3,
        "rates": 42,
        "taylor": 72,
        "pairs": 8,
    }.items():
        require(type(report[name]) is dict and len(report[name]) == count, "summary " + name)
    for name, n in {
        "mass": 160,
        "dual": 6,
        "taylor": 3,
        "pairs": 5,
        "rates": 5,
        "shape": 4,
        "counts": 3,
    }.items():
        require(
            all(type(row) is list and len(row) == n for row in report[name].values()), "group " + name
        )


def analysis_names():
    cells = expected_vectors()
    return {"coordinates.json", "0.json", "1.json"} | {f"{r}-{k}.bin" for k in cells for r in "01"}


def inspect_results(directory, index, batches, sites, axes, numerical, read, canonical, parse):
    """Require a bijection between generated keys, actual files and reconstructed values."""
    cells = expected_vectors()
    expected = analysis_names()
    require(type(index) is dict and index.keys() == expected, "analysis inventory")
    require(
        not directory.is_symlink()
        and directory.is_dir()
        and {p.name for p in directory.iterdir()} == expected,
        "analysis files",
    )

    def load(name):
        info = index[name]
        require(
            type(info) is list
            and len(info) == 2
            and type(info[0]) is int
            and 0 < info[0] <= 128 * 1024**2
            and type(info[1]) is str,
            "analysis binding",
        )
        return read(directory / name, info[0], info[1], exact=True)

    addresses, groups = coordinates(sites, axes)
    require(load("coordinates.json") == canonical(addresses), "coordinate order")
    findings = {}
    for run in "01":
        pending = set(cells)

        def confirm(key, values=None, unit=0, execution=run, available=pending):
            require(key in available, "missing or duplicate analysis " + key)
            data = load(f"{execution}-{key}.bin")
            try:
                check_vector(data, cells[key], values, unit)
            except Integrity as exc:
                raise Integrity(f"{execution}/{key} {exc}") from exc
            available.remove(key)

        saved = load(run + ".json")
        if numerical:
            report = Rebuild(batches[run], sites, addresses, groups, confirm).recompute()
            require(canonical(report) == saved, "analysis summary " + run)
            findings[run] = report["violations"]
        else:
            coverage(parse(saved), cells, groups)
            for key in cells:
                confirm(key)
        require(not pending, "unverified analysis")
    return findings
