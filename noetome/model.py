"""The legacy image is a fixed, read-only weight view shared with the C kernel."""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

REVISION = "0bd21da7698eaf29a0d7de3992de8a46ef624add"
CHECKPOINT = "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"
HEADER = (64, 172, 5, 8, 4, 512, 512)
NBYTES = 1056540
DEFAULT = Path("data/stories260K.bin")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def layout():
    dim, hidden, layers, queries, groups, vocab, context = HEADER
    head = dim // queries
    kv = groups * head
    yield "tok_embeddings.weight", (vocab, dim)
    for name, shape in (
        ("attention_norm", (dim,)),
        ("attention.wq", (dim, dim)),
        ("attention.wk", (kv, dim)),
        ("attention.wv", (kv, dim)),
        ("attention.wo", (dim, dim)),
        ("ffn_norm", (dim,)),
        ("feed_forward.w1", (hidden, dim)),
        ("feed_forward.w2", (dim, hidden)),
        ("feed_forward.w3", (hidden, dim)),
    ):
        for layer in range(layers):
            yield f"layers.{layer}.{name}.weight", shape
    yield "norm.weight", (dim,)
    yield "legacy.cos", (context, head // 2)
    yield "legacy.sin", (context, head // 2)


class Model:
    def __init__(self, path=DEFAULT):
        if sys.byteorder != "little":
            raise RuntimeError("little-endian host required")
        with Path(path).open("rb") as f:
            image = f.read(NBYTES + 1)
        if len(image) != NBYTES:
            raise ValueError("wrong file length")
        if struct.unpack_from("<7i", image) != HEADER:
            raise ValueError("wrong signed header")
        flat = np.frombuffer(image, dtype="<f4", offset=28)
        if not flat.flags.aligned or not np.isfinite(flat).all():
            raise ValueError("unaligned or non-finite payload")
        if sha(image) != CHECKPOINT:
            raise ValueError("wrong checkpoint hash")
        self._image = image
        self.arrays = {}
        offset = 0
        for name, shape in layout():
            end = offset + int(np.prod(shape))
            self.arrays[name] = flat[offset:end].reshape(shape)
            offset = end
        if offset != flat.size:
            raise ValueError("wrong terminal offset")

    @property
    def flat(self):
        return np.frombuffer(self._image, dtype="<f4", offset=28)


def integer(x, limit, label):
    if type(x) is not int or not 0 <= x < limit:
        raise ValueError(f"invalid {label}")
    return x


def tokens(obj):
    if type(obj) is not list or not 1 <= len(obj) <= 512:
        raise ValueError("expected 1..512 token IDs")
    return [integer(x, 512, "token") for x in obj]


def decode(raw):
    def reject(key):
        raise ValueError(f"invalid JSON constant {key}")

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    return json.loads(raw, parse_constant=reject, object_pairs_hook=unique)
