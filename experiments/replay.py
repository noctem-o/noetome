"""Audited readout-only V suffix and two FP64 controls. No saved-cache import API."""

import ctypes as c
import hashlib
import json
from pathlib import Path

import numpy as np

from noetome.engine import Edit, Engine, Int32, P, State, Z
from noetome.experiment import check_edit, prepare
from noetome.model import CHECKPOINT, sha, tokens
from noetome.trace import numerical_digest
from reference import fp64

VALUE = "attention.v"
KEY = "attention.k.rotated"
MIX = "attention.mix.before_O"
PROB = "attention.probabilities"


class Session:
    """Own one unedited snapshot. Never expose a continuation state or trust a caller's cache."""

    def __init__(self, ids):
        self.engine = Engine()
        self.ids = tuple(tokens(ids))
        self.binary = Path("build/suffix.so")
        self.lib = c.CDLL(str(self.binary))
        self.lib.nt_suffix.argtypes = [P, Z, P, Z, Int32, c.POINTER(Edit), P, Z, c.POINTER(State)]
        self.lib.nt_suffix.restype = Int32
        baseline, info = self.engine.run(ids, "full")
        self._snapshot = b"".join(
            baseline[k].tobytes() for k in ("residual.pre", KEY, VALUE, "logits")
        )
        self._order = info["order"]
        self._baseline = numerical_digest(baseline)
        self._identity = self.digest()

    def digest(self):
        # Bind layout/version, parents, token positions, profile, model, binary and contents.
        header = [
            "v1/pre,kr,v,logits",
            CHECKPOINT,
            self.ids,
            self.engine.profile,
            self.engine.binary_hash,
            sha(self.binary.read_bytes()),
            self._order,
            self._baseline,
            [],
        ]
        h = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode())
        h.update(self._snapshot)
        return h.hexdigest()

    def audited(self, ids, spec, hook=None):
        if (
            tuple(tokens(ids)) != self.ids
            or self.engine.profile != "strict"
            or self.digest() != self._identity
            or sha(self.engine.model._image) != CHECKPOINT
            or type(self._snapshot) is not bytes
            or spec.get("site") != VALUE
        ):
            raise ValueError("invalid cache provenance or site")
        n = len(ids)
        baseline = np.frombuffer(self._snapshot, "<f4")
        if not baseline.flags.aligned:
            raise ValueError("unaligned snapshot")
        edit, donor = prepare(self.engine, ids, spec, n - 1)
        full, _ = self.engine.run(ids, edit=edit)
        expected = check_edit(edit, donor)
        repeat, donor = prepare(self.engine, ids, spec, n - 1)
        states = (State * 2)()
        out = np.empty((n, 512), dtype="<f4")
        flat = self.engine.model.flat
        rc = self.lib.nt_suffix(
            flat.ctypes.data,
            flat.size,
            baseline.ctypes.data,
            baseline.size,
            n,
            repeat,
            out.ctypes.data,
            out.size,
            states,
        )
        if rc:
            raise ValueError(f"suffix returned {rc}")
        if hook:
            hook()
        if self.digest() != self._identity or expected != check_edit(repeat, donor):
            raise ValueError("changed baseline or edit")
        if full["logits"].tobytes() != out.tobytes():
            raise ArithmeticError("suffix mismatch, do not reuse")
        p = spec["position"]
        prefix = baseline[-n * 512 :].reshape(n, 512)[:p]
        if prefix.tobytes() != out[:p].tobytes():
            raise ArithmeticError("prefix changed")
        return {
            "logits": sha(out.tobytes()),
            "before": sha(expected[0]),
            "after": sha(expected[1]),
            "state": self._identity,
            "continuation": False,
        }


def suffix64(w, base, level, g, p, delta):
    """Recompute suffix queries and every affected higher-layer KV. No continuation."""
    n = len(base["logits"])
    x = base["residual.pre"][p:, level]
    phase = np.exp(1j * np.outer(np.arange(p, n), 10000.0 ** (-np.arange(4) / 4.0)))
    allowed = np.arange(n)[None, :] <= np.arange(p, n)[:, None]
    for block in range(level, 5):
        weights = fp64.block_weights(w, block)
        u = fp64.norm(x, weights["attention_norm"])

        def projection(kind):
            return (u @ weights["attention.w" + kind].T).reshape(n - p, -1, 8)

        q = fp64.rotate(projection("q"), phase)
        k = np.concatenate([base[KEY][:p, block], fp64.rotate(projection("k"), phase)])
        v = np.concatenate([base[VALUE][:p, block], projection("v")])
        if block == level:
            v[p, g] += delta
        scores = np.einsum("thd,shd->ths", q, np.repeat(k, 2, axis=1)) / np.sqrt(8.0)
        scores = np.where(allowed[:, None, :], scores, -np.inf)
        mass = np.exp(scores - scores.max(axis=2, keepdims=True))
        prob = mass / mass.sum(axis=2, keepdims=True)
        mix = np.einsum("ths,shd->thd", prob, np.repeat(v, 2, axis=1))
        x = fp64.finish(x, mix, weights)["residual.post"]
    return np.concatenate([base["logits"][:p], fp64.readout(w, x)[1]])


def predict_mix(base, level, g, p, delta):
    mix = base[MIX][:, level].copy()
    heads = slice(2 * g, 2 * g + 2)
    mix[p:, heads] += base[PROB][p:, level, heads, p, None] * delta
    return mix


def last_only(w, base, g, p, delta):
    """No trajectory is returned. Only valid for edits to V in the last block."""
    mix = base[MIX][-1:, 4].copy()
    for h in (2 * g, 2 * g + 1):
        mix[0, h] += base[PROB][-1, 4, h, p] * delta
    x = fp64.finish(base["residual.pre"][-1:, 4], mix, fp64.block_weights(w, 4))
    return fp64.readout(w, x["residual.post"])[1][0]


def counterfactual(w, ids, base, level, g, p, delta, stale=False):
    def hook(site, layer, arr):
        if site == VALUE and layer == level:
            arr[p, g] += delta
        elif stale and layer > level and site in (VALUE, KEY):
            arr[p:] = base[site][p:, layer]

    return fp64.evaluate(w, ids, hook)
