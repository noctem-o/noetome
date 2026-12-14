"""R2 uses only named weights from the pinned torch archive. No R1/R3 helpers."""

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

PT = "eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1"


def weights(path="data/stories260K.pt"):
    import torch

    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PT:
        raise ValueError("unrecognised PyTorch archive")
    torch.set_num_threads(1)
    saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    state = {name.removeprefix("_orig_mod."): tensor for name, tensor in saved["model"].items()}
    a = saved["model_args"]
    if [a[k] for k in ("n_layers", "vocab_size", "dim", "n_heads", "n_kv_heads", "max_seq_len")] != [
        5,
        512,
        64,
        8,
        4,
        512,
    ]:
        raise ValueError("wrong architecture")
    if len(state) != 48 or not torch.equal(state["tok_embeddings.weight"], state["output.weight"]):
        raise ValueError("expected 47 tensors and tied output")
    arrays = {}
    for name, tensor in state.items():
        if tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError(name)
        arr = tensor.numpy().astype(np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(name)
        arr.flags.writeable = False
        arrays[name] = arr
    return arrays


def norm(x, weight):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1.0e-5) * weight


def rotate(x, phase):
    z = x[..., ::2] + 1j * x[..., 1::2]
    z = z * phase[:, None, :]
    return np.stack((z.real, z.imag), axis=-1).reshape(x.shape)


def finish(x, mix, w):
    att = mix.reshape(len(x), 64) @ w["attention.wo"].T
    residual = x + att
    u = norm(residual, w["ffn_norm"])
    gate = u @ w["feed_forward.w1"].T
    other = u @ w["feed_forward.w3"].T
    product = gate / (1 + np.exp(-gate)) * other
    down = product @ w["feed_forward.w2"].T
    return {
        "attention.output": att,
        "residual.attention": residual,
        "ffn.rms.input": residual,
        "ffn.rms.output": u,
        "ffn.w1": gate,
        "ffn.w3": other,
        "ffn.product": product,
        "ffn.w2": down,
        "residual.post": residual + down,
    }


def block_weights(state, layer):
    prefix = f"layers.{layer}."
    return {k[len(prefix) : -len(".weight")]: v for k, v in state.items() if k.startswith(prefix)}


def readout(state, x):
    final = norm(x, state["norm.weight"])
    return final, final @ state["output.weight"].T


def evaluate(state, ids, intervene=None, *, phase_override=None, wide=False):
    """Sequence-major attention. A hook, if present, mutates only newly computed rows."""
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not 1 <= len(ids) <= 512
        or np.any((ids < 0) | (ids > 511))
    ):
        raise ValueError("token array")
    n = len(ids)
    phase = np.exp(1j * np.outer(np.arange(n), 10000.0 ** (-np.arange(4) / 4.0)))
    if phase_override is not None:
        phase = phase_override
    allowed = np.tri(n, dtype=bool)
    x = state["tok_embeddings.weight"][ids]
    cuts = {"embedding": x}
    layers = []
    for layer in range(5):
        w = block_weights(state, layer)
        if intervene:
            x = x.copy()
            intervene("residual.pre", layer, x)
        a = norm(x, w["attention_norm"])
        q, k, v = [(a @ w["attention.w" + op].T).reshape(n, -1, 8) for op in "qkv"]
        qr, kr = rotate(q, phase), rotate(k, phase)
        if intervene:
            intervene("attention.v", layer, v)
            intervene("attention.k.rotated", layer, kr)
        # Broadcast a group across its two queries, keeping group and query separate.
        scaled = np.einsum("tghd,sgd->tghs", qr.reshape(n, 4, 2, 8), kr) / np.sqrt(
            np.longdouble(8) if wide else 8.0
        )
        scores = scaled.reshape(n, 8, n)
        safe = np.where(allowed[:, None, :], scores, -np.inf)
        mass = np.exp(safe - safe.max(axis=-1, keepdims=True))
        prob = mass / mass.sum(axis=-1, keepdims=True)
        mix = np.einsum("tghs,sgd->tghd", prob.reshape(n, 4, 2, n), v).reshape(n, 8, 8)
        if intervene:
            intervene("attention.mix.before_O", layer, mix)
        block = {
            "residual.pre": x,
            "attention.rms.output": a,
            "attention.q": q,
            "attention.k": k,
            "attention.v": v,
            "attention.q.rotated": qr,
            "attention.k.rotated": kr,
            "attention.scores": np.where(allowed[:, None, :], scores, 0.0),
            "attention.probabilities": prob,
            "attention.mix.before_O": mix,
            **finish(x, mix, w),
        }
        x = block["residual.post"]
        layers.append(block)
    for key in layers[0]:
        cuts[key] = np.stack([b[key] for b in layers], axis=1)
    cuts["final.rms"], cuts["logits"] = readout(state, x)
    return cuts
