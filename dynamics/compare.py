"""First pass on immutable worker responses. Arithmetic in exact scaled integers.

This stage stores discrepancies and engineering control observations. There
is no threshold table, pass criterion for cross-path errors or case selector.
"""

import itertools
import math
import struct
from collections import defaultdict

from . import layout

WHOLE = layout.VALID + 1
READOUTS = ("post5.last", "logits.last", "margin.last")
UNRESOLVED = ["limits", "precision", "step", "sign", "rate", "qualification"]


def address_book():
    cells = defaultdict(list)
    locations = []
    events = []
    for i, name in enumerate(layout.SITES):
        extents = [range(n) for _, n in layout.CASE["axes"][name]]
        for coord in itertools.product(*extents):
            t = coord[0]
            if i in (8, 9) and coord[-1] > t:
                continue
            layer = -1 if i == 0 else 5 if i >= 20 else coord[1]
            j = len(locations)
            group = name if i in (0, 20, 21) else f"{name}.{layer}"
            cells[group].append(j)
            if i == 19 and layer == 4 and t == 3:
                cells[READOUTS[0]].append(j)
            if i == 21 and t == 3:
                cells[READOUTS[1]].append(j)
            event = (8, coord[2], i) if i in (8, 9, 10) else (i,)
            events.append((t, layer, event, j))
            locations.append([name, coord, None])
    if len(locations) != layout.VALID:
        raise ArithmeticError("valid tuple count")
    physical = []
    for rank, (_, _, _, idx) in enumerate(sorted(events)):
        locations[idx][2] = rank
        physical.append(idx)
    cells[READOUTS[2]].append(len(locations))
    locations.append([READOUTS[2], [], len(locations)])
    cells["all"] = physical
    return locations, cells


def dyad(value, scale):
    if not value:
        return "0"
    shift = (value & -value).bit_length() - 1
    return f"{value >> shift:x}@{shift - scale}"


def pack(values, scale):
    buf = bytearray()
    for value in values:
        if not value:
            buf.extend(b"\0\0")
            continue
        tail = (value & -value).bit_length() - 1
        significand = abs(value) >> tail
        length = (significand.bit_length() + 7) // 8
        if length > 17000 or abs(tail - scale) > 140000:
            raise ArithmeticError("derived wire bound")
        buf.extend(struct.pack("<hi", -length if value < 0 else length, tail - scale))
        buf.extend(significand.to_bytes(length, "little"))
    return bytes(buf)


def loss(values, comp, errors, indices, scale):
    first = None
    absolute = mixed = indices[0]
    peak = weighted = total = changed = lost = 0
    den = 1 << scale
    for i in indices:
        d = errors[i]
        if not d:
            continue
        if first is None:
            first = i
        changed += 1
        lost += int(not values[i])
        size = abs(d)
        total += d * d
        if size > peak:
            peak, absolute = size, i
        base = (1 << scale) + abs(comp[i])
        if size * den > weighted * base:
            weighted, den, mixed = size, base, i
    return [
        len(indices),
        changed,
        first,
        absolute,
        dyad(errors[absolute], scale),
        mixed,
        dyad(errors[mixed], scale),
        dyad((1 << scale) + abs(comp[mixed]), scale),
        dyad(total, 2 * scale),
        lost,
    ]


def difference(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def signed_grid(precision):
    for direction in layout.CASE["labels"]:
        for k in [8] if direction == "zero" else range(9):
            yield direction, k, f"C{precision}-{direction}-{k}", f"D{precision}-{direction}-{k}"


def narrow_fp(spec, data):
    arrays = {}
    for f in layout.describe(spec, data):
        name = f["name"]
        values = struct.unpack_from(f"<{f['size'] // 8}d", data, f["offset"])
        if not all(map(math.isfinite, values)):
            raise ArithmeticError("nonfinite " + name)
        if name.endswith(("/attention.scores", "/attention.probabilities")) or name == "shift":
            retained = []
            for row in range(4 * 5 * 8):
                first = row * 4
                stop = first + 1 + row // 40
                if any(struct.pack("<d", x) != bytes(8) for x in values[stop : first + 4]):
                    raise ValueError("dense tail")
                retained.extend(values[first:stop])
            values = retained
        arrays[name] = values
    return arrays


def choose_scale(blobs):
    # Includes all binary64 subnormals plus guard space for h and probes.
    low, high = -1074, 1024
    for name, blob in blobs.items():
        if name.startswith("C"):
            step = int(name[1:4]) // 8 + 9
            for pos in range(12, 11 + layout.VALID * step, step):
                e = struct.unpack_from("<q", blob, pos)[0]
                if abs(e) > 65536:
                    raise ValueError("exponent")
                low = min(low, e)
                high = max(high, e + 384)
    if (high - low + 48) * WHOLE * 300 > (8 << 30) * 8:
        raise MemoryError("projected analysis exceeds 8 GiB of significands")
    return 48 - low


def unpack(frame, bits, kind, n, scale):
    stride = bits // 8 + 9
    if frame[:11] != struct.pack("<4sHBI", b"DYO1", bits, kind, n) or len(frame) != 11 + stride * n:
        raise ValueError("C frame")
    values = []
    for pos in range(11, len(frame), stride):
        sign, exp = struct.unpack_from("<Bq", frame, pos)
        m = int.from_bytes(frame[pos + 9 : pos + stride], "little")
        if sign > 1 or abs(exp) > 65536 or (m.bit_length() != bits if m else exp != 0):
            raise ValueError("C scalar")
        values.append((-m if sign else m) << (exp + scale))
    return values


def mass(rows, primal, scale, shifts=None):
    unit = 1 << scale
    output = []
    j = 0
    for t in range(4):
        for _ in range(40):
            row = rows[j : j + t + 1]
            s = sum(row)
            fields = [dyad(s - (unit if primal else 0), scale), dyad(sum(map(abs, row)), scale)]
            if shifts is not None:
                fields.extend(
                    [
                        dyad(max(map(abs, shifts[j : j + t + 1])), scale),
                        dyad(max(map(abs, row)) * abs(unit - s), scale * 2),
                    ]
                )
            output.append(fields)
            j += t + 1
    if len(rows) != j:
        raise ArithmeticError("mass count")
    return output


def emit(directory, inventory, name, data):
    with (directory / name).open("xb") as f:
        f.write(data)
    inventory[name] = [len(data), layout.digest(data)]


class Recorder:
    def __init__(self, root, iteration, inventory, coords, cells):
        self.directory = root / "analysis"
        self.id = str(iteration)
        self.inventory = inventory
        self.blobs = {}
        for spec in layout.schedule():
            branch = root / "branches" / (self.id + "-" + spec["key"])
            self.blobs[spec["key"]] = (branch / "payload.bin").read_bytes()
        self.scale = choose_scale(self.blobs)
        self.cells = cells
        self.last = [i for name in READOUTS for i in cells[name]]
        self.prefix = [
            j for j, (name, c, _) in enumerate(coords) if c and (c[0] < 3 or name == "embedding")
        ]
        self.prob = [j for j, (name, _, _) in enumerate(coords) if name == "attention.probabilities"]
        self.report = {
            k: {}
            for k in ("loss", "mass", "dual", "rates", "shape", "margins", "counts", "taylor", "pairs")
        }
        self.report.update(writes={"A": 0, "B": 0, "C": 0}, violations=[], unresolved=UNRESOLVED)

    def check(self, condition, label):
        if not condition:
            self.report["violations"].append(label)

    def number(self, x):
        a, b = x.as_integer_ratio()
        return a << (self.scale - (b.bit_length() - 1))

    def text(self, x):
        return dyad(x, self.scale)

    def put(self, name, x, scale=None):
        emit(
            self.directory,
            self.inventory,
            f"{self.id}-{name}.bin",
            pack(x, self.scale if scale is None else scale),
        )

    def compare(self, name, x, ref):
        errors = difference(x, ref)
        self.put(name, errors)
        self.report["loss"][name] = {
            cell: loss(x, ref, errors, loc, self.scale) for cell, loc in self.cells.items()
        }
        return errors

    def observe(self, name, x, primal, fp=False, shifts=None):
        if len(x) != WHOLE:
            raise ValueError("observation count")
        self.report["margins"][name] = self.text(x[-1])
        count = sum(0 < abs(z) < (1 << (self.scale - 1022)) for z in x[:-1]) if fp else None
        self.report["counts"][name] = [len(x) - 1, x[:-1].count(0), count]
        self.report["mass"][name] = mass([x[j] for j in self.prob], primal, self.scale, shifts)
        return x

    def fp(self):
        native, a, b = [narrow_fp(spec, self.blobs[spec["key"]]) for spec in list(layout.schedule())[:3]]
        output = {}
        for path, inputs, forward in [("A", a, native), ("B", b, b)]:

            def collect(bundle, key):
                return [self.number(u) for name in layout.SITES for u in bundle[key + "/" + name]]

            pv = collect(forward, "primal")
            y = forward["primal/logits"]
            pv.append(self.number(y[-505] - y[-493]))
            shift = list(map(self.number, inputs["shift"]))
            output[path] = {"primal": self.observe(path, pv, True, True, shift)}
            self.check(not any(inputs["before"]), path + "-before")
            for i, label in enumerate(layout.CASE["labels"]):
                tangent = collect(inputs, "push/" + label)
                logits = inputs[f"push/{label}/logits"]
                self.check(inputs["slope"][i] == logits[-505] - logits[-493], path + "-slope-" + label)
                tangent.append(self.number(inputs["slope"][i]))
                self.check(not any(tangent[j] for j in self.prefix), path + "-causal-" + label)
                self.check(label != "zero" or not any(tangent), path + "-null")
                after = inputs["after"][64 * i : 64 * i + 64]
                self.check(
                    after
                    == tuple(layout.CASE["directions"][i])
                    == inputs[f"push/{label}/residual.pre"][960:1024],
                    path + "-write-" + label,
                )
                self.report["writes"][path] += 1
                output[path][label] = self.observe(path + "-" + label, tangent, False, True)
                if path == "B":
                    other = collect(b, "conditional/" + label)
                    y = b["conditional/" + label + "/logits"]
                    other.append(self.number(y[-505] - y[-493]))
                    self.observe("conditional-" + label, other, False, True)
                    self.check(
                        not any(self.compare("conditional-" + label, tangent, other)),
                        "conditional-" + label,
                    )
        self.dualities(output, b["pull"])
        return output

    def dualities(self, fp, pulls):
        for j, name in enumerate(layout.CASE["labels"]):
            seed = [int(8 * x) for x in layout.CASE["directions"][j]]
            w = [int(8 * x) for x in layout.CASE["probe"]]
            for path in ("A", "B"):
                cells = []
                for i in range(6):
                    x = fp[path][name]
                    out = self.cells[f"residual.post.{i}"][-64:] if i < 5 else None
                    lhs = (
                        x[-1] if out is None else sum(x[k] * a for k, a in zip(out, w, strict=True)) // 8
                    )
                    rhs = (
                        sum(
                            self.number(z) * v
                            for z, v in zip(pulls[i * 256 + 192 : (i + 1) * 256], seed, strict=True)
                        )
                        // 8
                    )
                    cells.append(
                        list(map(self.text, [lhs, rhs, lhs - rhs, (1 << self.scale) + abs(rhs)]))
                    )
                self.report["dual"][path + "-" + name] = cells

    def mpfr(self):
        grid = {}
        for spec in layout.schedule():
            if spec["path"] != "C":
                continue
            key, p = spec["key"], spec["p"]
            raw = self.blobs[key]
            size = 11 + layout.VALID * (9 + p // 8)
            x = unpack(raw[:size], p, 3, layout.VALID, self.scale)
            x.append(x[-505] - x[-493])
            grid[key] = self.observe(key, x, True)
            if spec["direction"] is None:
                continue
            width = 11 + 64 * (9 + p // 8)
            u = unpack(raw[size : size + width], p, 4, 64, self.scale)
            v = unpack(raw[size + width :], p, 5, 64, self.scale)
            source = grid[f"C{p}"]
            j = layout.CASE["labels"].index(spec["direction"])
            step = layout.CASE["steps"][spec["k"]]
            change = [spec["sign"] * (self.number(a) >> -step) for a in layout.CASE["directions"][j]]
            indices = self.cells["residual.pre.0"][-64:]
            self.check(
                u == [source[i] for i in indices]
                and v == [x[i] for i in indices]
                and difference(v, u) == change,
                key + "-edit",
            )
            self.report["writes"]["C"] += 1
            inc = difference(x, source)
            self.check(not any(inc[i] for i in self.prefix), key + "-causal")
            if spec["direction"] == "zero":
                self.check(not any(inc), key + "-null")
            grid["inc-" + key] = inc
            self.put("inc-" + key, inc)
        for p in layout.CASE["precision"]:
            for d, k, stem, name in signed_grid(p):
                shift = -layout.CASE["steps"][k] - 1
                central = [a << shift for a in difference(grid[stem + "p"], grid[stem + "m"])]
                grid[name] = self.observe(name, central, False)
                self.put(name, central)
        return grid

    def refinement(self, grid):
        gaps = {}
        for coarse, fine in [(160, 256), (256, 384)]:
            names = [f"C{coarse}"]
            for _, _, stem, central in signed_grid(coarse):
                names.extend([stem + "m", stem + "p", "inc-" + stem + "m", "inc-" + stem + "p", central])
            for key in names:
                gaps[key] = self.compare(
                    "gap-" + key, grid[key], grid[key.replace(str(coarse), str(fine))]
                )
        for p in (160, 256, 384):
            for label in ("e5", "alternating"):
                step = {}
                for k in range(1, 9):
                    key = f"D{p}-{label}-{k}"
                    prev = f"D{p}-{label}-{k - 1}"
                    now = step[k] = self.compare("step-" + key, grid[prev], grid[key])
                    if k > 1:
                        prior = step[k - 1]
                        self.report["rates"][key] = [
                            "step-" + key,
                            "step-" + prev,
                            prior.count(0),
                            sum(abs(a) > abs(b) for a, b in zip(now, prior, strict=True)),
                            sum((a < 0 < b) or (b < 0 < a) for a, b in zip(now, prior, strict=True)),
                        ]
                if p == 384:
                    noise = [
                        max(map(abs, col))
                        for col in zip(*(gaps[f"D256-{label}-{k}"] for k in (6, 7, 8)), strict=True)
                    ]
                    masks = [
                        step_mask(abs(a), abs(b), abs(c), n)
                        for a, b, c, n in zip(step[6], step[7], step[8], noise, strict=True)
                    ]
                    self.put("noise-" + label, noise)
                    self.put("shape-" + label, masks, 0)
                    self.report["shape"][label] = [masks.count(i) for i in range(4)]
        return gaps

    def taylor(self, fp, grid, gaps):
        for path in ("A", "B"):
            for label in ("e5", "alternating"):
                for sign, suffix in [(-1, "m"), (1, "p")]:
                    group = path + "-" + label + "-" + suffix
                    keys = []
                    for k, power in enumerate(layout.CASE["steps"]):
                        name = f"{path}-{label}-{k}{suffix}"
                        keys.append(name)
                        inc = grid[f"inc-C384-{label}-{k}{suffix}"]
                        gap = gaps[f"inc-C256-{label}-{k}{suffix}"]
                        predicted = [sign * (fp[path][label][i] >> -power) for i in self.last]
                        residual = difference([inc[i] for i in self.last], predicted)
                        self.put("pred-" + name, predicted)
                        self.put("res-" + name, residual)
                        fields = []
                        for a, b in [(0, 64), (64, 576), (576, 577)]:
                            rr = sum(d * d for d in residual[a:b])
                            nn = 4 * sum(gap[i] ** 2 for i in self.last[a:b])
                            fields.append([dyad(rr, 2 * self.scale), dyad(nn, 2 * self.scale)])
                        self.report["taylor"][name] = fields
                    self.report["pairs"][group] = [[keys[i], keys[i + 1]] for i in range(5)]

    def process(self):
        fp = self.fp()
        grid = self.mpfr()
        for key in ("primal", *layout.CASE["labels"]):
            a, b = fp["A"][key], fp["B"][key]
            c = grid["C384" if key == "primal" else "D384-" + key + "-8"]
            for pair, x, y in [("AB", a, b), ("AC", a, c), ("BC", b, c)]:
                self.compare(pair + "-" + key, x, y)
        changes = self.refinement(grid)
        self.taylor(fp, grid, changes)
        self.report["violations"].sort()
        emit(self.directory, self.inventory, self.id + ".json", layout.encode(self.report))


def step_mask(d6, d7, d8, noise):
    return int(16 * d8 <= d7 + 128 * noise) + 2 * int(256 * d8 <= d6 + 2048 * noise)


def analyse(root):
    directory = root / "analysis"
    directory.mkdir()
    inventory = {}
    locations, cells = address_book()
    emit(directory, inventory, "coordinates.json", layout.encode(locations))
    for i in range(2):
        Recorder(root, i, inventory, locations, cells).process()
    return inventory
