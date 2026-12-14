"""Physical event order, axis contract and shape checks shared by the reader."""

from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

import numpy as np

from .model import integer

# Last dimension of a score or probability row is the key position.
SITES = (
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
WIDTH = (64, 64, 64, 8, 8, 8, 8, 8, 0, 0, 8, 64, 64, 64, 64, 172, 172, 172, 64, 64, 64, 512)
HEADS = {3, 6, 8, 9, 10}
GROUPS = {4, 5, 7}
GLOBAL = {0, 20, 21}
RECORD = Struct("<5i")
BINARY32 = np.dtype("<f4")


@dataclass(frozen=True)
class Selection:
    sites: tuple
    position: int = -1
    layer: int = -1
    head: int = -1
    group: int = -1

    def axis(self, key, n):
        i = getattr(self, key)
        return range(n) if i < 0 else range(i, i + 1)

    def axes(self, site, n):
        axes = {"position": self.axis("position", n)}
        if site not in GLOBAL:
            axes["layer"] = self.axis("layer", 5)
        if site in HEADS:
            axes["head"] = self.axis("head", 8)
        if site in GROUPS:
            axes["group"] = self.axis("group", 4)
        axes["key" if site in (8, 9) else "channel"] = range(WIDTH[site] or n)
        return axes

    def shape(self, site, n):
        return tuple(map(len, self.axes(site, n).values()))

    def capacity(self, n, itemsize=4):
        # At most one 20-byte header per leading coordinate. No hidden O(T²)
        # allocation for a single selected row or an unobserved attention site.
        total = 0
        for site in self.sites:
            shape = self.shape(site, n)
            total += int(np.prod(shape[:-1])) * (20 + itemsize * shape[-1])
        return total

    def events(self, n):
        sites = set(self.sites)
        for t in self.axis("position", n):
            if 0 in sites:
                yield t, -1, 0, -1, 64
            for layer in self.axis("layer", 5):
                for i in range(1, 8):
                    if i in sites:
                        unit = self.head if i in HEADS else self.group if i in GROUPS else -1
                        yield t, layer, i, unit, 8 if unit >= 0 else 32 if i in GROUPS else 64
                for head in self.axis("head", 8):
                    for i in (8, 9, 10):
                        if i in sites:
                            yield t, layer, i, head, WIDTH[i] or t + 1
                for i in range(11, 20):
                    if i in sites:
                        yield t, layer, i, -1, WIDTH[i]
            for i in (20, 21):
                if i in sites:
                    yield t, -1, i, -1, WIDTH[i]


def select(plan, n):
    if plan == "none":
        return Selection(())
    if plan == "full":
        return Selection(tuple(range(len(SITES))))
    keys = {"sites", "layer", "position", "head", "group"}
    if type(plan) is not dict or plan.keys() - keys:
        raise ValueError("unknown trace selection")
    names = plan.get("sites")
    if type(names) is not list or not names or any(s not in SITES[:-1] for s in names):
        raise ValueError("select known intermediate sites (all logits are always saved)")
    if len(set(names)) != len(names):
        raise ValueError("duplicate site")
    indices = tuple(sorted(SITES.index(s) for s in names))
    for key, limit in (("position", n), ("layer", 5), ("head", 8), ("group", 4)):
        if key in plan:
            integer(plan[key], limit, key)
    if "head" in plan and not HEADS.intersection(indices):
        raise ValueError("no query-head axis")
    if "group" in plan and not GROUPS.intersection(indices):
        raise ValueError("no group axis")
    if "layer" in plan and GLOBAL.issuperset(indices):
        raise ValueError("no layer axis")
    return Selection(indices, *(plan.get(k, -1) for k in ("position", "layer", "head", "group")))


def unpack(raw, n, selection, dtype=BINARY32):
    """Check every event header before assigning row data. Zero-fill only masked tails."""
    arrays = {SITES[i]: np.zeros(selection.shape(i, n), dtype=dtype) for i in selection.sites}
    offset = 0
    events = sha256()
    for expected in selection.events(n):
        if len(raw) - offset < RECORD.size or RECORD.unpack_from(raw, offset) != expected:
            raise ValueError(f"unexpected event at byte {offset}, expected {expected}")
        events.update(raw[offset : offset + RECORD.size])
        offset += RECORD.size
        t, level, i, h, count = expected
        value = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
        offset += dtype.itemsize * count
        idx = (t if selection.position < 0 else 0,)
        if level >= 0:
            idx += (level if selection.layer < 0 else 0,)
        if h >= 0:
            filtered = selection.head if i in HEADS else selection.group
            idx += (h if filtered < 0 else 0,)
        arrays[SITES[i]][idx].reshape(-1)[:count] = value
    if offset != len(raw):
        raise ValueError("surplus trace bytes")
    if any(not np.isfinite(x).all() for x in arrays.values()):
        raise ArithmeticError("nonfinite trace")
    return arrays, events.hexdigest()


def numerical_digest(arrays):
    h = sha256()
    for name in sorted(arrays):
        a = arrays[name]
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()
