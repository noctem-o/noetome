"""Path B. Standalone named-weight CPU graph and automatic differentiation.

Positions are simultaneous, including in reverse mode. No tape, binary
offsets, external graph implementation, generated code or custom backward.
"""

import io
import math
import struct
import sys
from hashlib import sha256
from pathlib import Path

import torch
from torch import func
from torch.nn import functional as nn

from .runtime import measured, read_exact

F = torch.float64
MODEL = "eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1"
BODY = "26fb213c5db9340f59d9febf2f3170dea70dff9878bf66234aea1fb28d62bbad"


def parameters():
    source = Path("data/stories260K.pt").read_bytes()
    if sha256(source).hexdigest() != MODEL:
        raise ValueError("unregistered checkpoint")
    raw = torch.load(io.BytesIO(source), map_location="cpu", weights_only=True)["model"]
    dims = {
        "attention.wq": (64, 64),
        "attention.wk": (32, 64),
        "attention.wv": (32, 64),
        "attention.wo": (64, 64),
        "feed_forward.w1": (172, 64),
        "feed_forward.w2": (64, 172),
        "feed_forward.w3": (172, 64),
        "attention_norm": (64,),
        "ffn_norm": (64,),
    }
    want = {"tok_embeddings": (512, 64), "output": (512, 64), "norm": (64,)}
    for layer in range(5):
        want.update({f"layers.{layer}.{name}": shape for name, shape in dims.items()})
    if set(raw) != {f"_orig_mod.{name}.weight" for name in want}:
        raise ValueError("missing or unexpected parameter")
    result = {}
    for name, shape in want.items():
        x = raw[f"_orig_mod.{name}.weight"]
        if (
            x.shape != shape
            or x.dtype != torch.float32
            or x.requires_grad
            or not torch.isfinite(x).all()
        ):
            raise ValueError(name)
        result[name] = x.to(device="cpu", dtype=F)
    if octets(result["output"]) != octets(result["tok_embeddings"]):
        raise ValueError("untied classifier")
    return result


def octets(x):
    if x.device.type != "cpu" or x.dtype != F or x.requires_grad:
        raise ValueError("FP64 CPU outputs only")
    return x.contiguous().numpy().tobytes()


def rms(x, gain):
    return gain * (x / torch.sqrt(torch.mean(x.square(), dim=-1, keepdim=True) + 1e-5))


def rotate(x):
    phase = torch.arange(len(x), dtype=F)[:, None, None] / torch.tensor([1, 10, 100, 1000], dtype=F)
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = torch.cos(phase), torch.sin(phase)
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)


def attention(q, k, v):
    """Each selected key is owned by two adjacent queries. No masked infinity."""
    keys = k.repeat_interleave(2, dim=1)
    values = v.repeat_interleave(2, dim=1)
    scores = torch.einsum("thd,ihd->thi", q, keys) / math.sqrt(8)
    observed, probabilities, mixed = [], [], []
    for t in range(len(q)):
        row = scores[t, :, : t + 1]
        p = torch.softmax(row, dim=-1)
        mixed.append(torch.einsum("hi,ihd->hd", p, values[: t + 1]))
        padding = (0, len(q) - t - 1)
        observed.append(nn.pad(row, padding))
        probabilities.append(nn.pad(p, padding))
    return torch.stack(observed), torch.stack(probabilities), torch.stack(mixed)


def product(a, c):
    return nn.silu(a) * c


def sequence(weights, lookup, pre):
    x = pre
    history = []
    for layer in range(5):

        def weight(key, l=layer):
            return weights[f"layers.{l}.{key}"]

        u = rms(x, weight("attention_norm"))
        q = nn.linear(u, weight("attention.wq")).unflatten(1, (8, 8))
        k = nn.linear(u, weight("attention.wk")).unflatten(1, (4, 8))
        v = nn.linear(u, weight("attention.wv")).unflatten(1, (4, 8))
        rq, rk = rotate(q), rotate(k)
        scores, probs, mix = attention(rq, rk, v)
        add = nn.linear(mix.flatten(1), weight("attention.wo"))
        r = x + add
        y = rms(r, weight("ffn_norm"))
        a = nn.linear(y, weight("feed_forward.w1"))
        c = nn.linear(y, weight("feed_forward.w3"))
        gate = product(a, c)
        down = nn.linear(gate, weight("feed_forward.w2"))
        end = r + down
        history.append((x, u, q, k, v, rq, rk, scores, probs, mix, add, r, r, y, a, c, gate, down, end))
        x = end
    final = rms(x, weights["norm"])
    packed = tuple(torch.stack(site, dim=1) for site in zip(*history, strict=True))
    return lookup, *packed, final, nn.linear(final, weights["output"])


def shifts(scores):
    rows = []
    for t in range(len(scores)):
        active = scores[t, ..., : t + 1]
        _, shifted = func.jvp(lambda x: torch.softmax(x, dim=-1), (active,), (torch.ones_like(active),))
        rows.append(nn.pad(shifted, (0, len(scores) - t - 1)))
    return torch.stack(rows)


def margin(logits):
    return logits[-1, 7] - logits[-1, 19]


def evaluate(weights, ids, directions, probe):
    fixed = nn.embedding(ids, weights["tok_embeddings"])

    def full(delta):
        return sequence(weights, fixed, fixed + delta)

    def conditional(last):
        x = torch.cat((fixed[:-1], (fixed[-1] + last)[None, :]))
        return sequence(weights, fixed, x)

    def probes(delta):
        y = full(delta)
        return torch.cat((y[19][-1] @ probe, margin(y[21]).reshape(1)))

    origin = torch.zeros_like(fixed)
    primal = full(origin)
    pushes, controls = [], []
    for direction in directions:
        seed = nn.pad(direction.unsqueeze(0), (0, 0, 3, 0))
        base, push = func.jvp(full, (origin,), (seed,))
        alternate, control = func.jvp(conditional, (origin[-1],), (direction,))
        for const, x, other in zip(primal, base, alternate, strict=True):
            if octets(const) != octets(x) or octets(x) != octets(other):
                raise ArithmeticError("forward transforms changed primal")
        pushes.extend(push)
        controls.extend(control)
    baseline, pullback = func.vjp(probes, origin)
    if octets(baseline) != octets(probes(origin)):
        raise ArithmeticError("reverse transform changed primal")
    pull = torch.stack([pullback(w)[0] for w in torch.eye(6, dtype=F)])
    before = torch.stack([pushes[i][-1] for i in range(0, len(pushes), 22)])
    after = torch.stack([pushes[i][-1, 0] for i in range(1, len(pushes), 22)])
    slopes = torch.stack([margin(pushes[i]) for i in range(21, len(pushes), 22)])
    return (*primal, *pushes, *controls, pull, shifts(primal[8]), before, after, slopes)


def main():
    body = read_exact(16 + 4 * 64 * 8)
    if sha256(body).hexdigest() != BODY:
        raise ValueError("development input only")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # Poisoning uninitialised memory alone can set FE_INVALID in tensor creation.
    # All graph inputs are explicitly initialised. Keep deterministic dispatch.
    torch.utils.deterministic.fill_uninitialized_memory = False
    with (
        torch.autograd.grad_mode.set_multithreading_enabled(False),
        measured(torch.get_num_threads()) as details,
    ):
        ids = torch.tensor(struct.unpack_from("<4i", body), dtype=torch.long)
        vectors = torch.tensor(struct.unpack_from("<256d", body, 16), dtype=F).reshape(4, 64)
        result = evaluate(parameters(), ids, vectors[:3], vectors[3])
        tasks = [(d / "comm").read_text() for d in Path("/proc/self/task").iterdir()]
        details.extend(
            [
                3,
                6,
                torch.get_num_threads(),
                torch.get_num_interop_threads(),
                len(tasks),
                sum(name.startswith("cuda") for name in tasks),
            ]
        )
    for x in result:
        sys.stdout.buffer.write(octets(x))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
