"""One write from a fresh run. The same donor recipe is resolved per evaluator."""

import numpy as np

from noetome.experiment import check_edit, donor_value, prepare
from reference import fp64

MIX = "attention.mix.before_O"
PRE = "residual.pre"
VALUE = "attention.v"
PANEL = (
    "short-00-story",
    "medium-00-story",
    "prefix-00-story",
    "prefix-00-shuffle",
    "prefix-00-uniform",
    "boundary-31",
    "sensitive-0",
)
STEPS = (2**-10, 2**-20, 2**-30)


def treatments(n):
    final = dict(site=MIX, position=n - 1, layer=0, head=3)
    v = dict(site=VALUE, position=n // 2, layer=2, group=3)
    edits = {
        "unit": dict(**final, operation="scale", factor=1.0),
        "add_zero": dict(**v, operation="add", vector=[0.0] * 8),
        "outside": dict(site=MIX, position=n // 2, layer=4, head=2, operation="zero"),
        "v_replace": dict(**v, operation="replace", donor=dict(tokens=[1], position=0)),
        "v_add": dict(**v, operation="add", vector=[0.125, -0.0625] + [0.0] * 6),
        "pre_zero": dict(site=PRE, position=n - 1, layer=3, operation="zero"),
        "head_add": dict(
            site=MIX, position=n - 1, layer=1, head=7, operation="add", vector=[0.125] + [0.0] * 7
        ),
    }
    for key, alpha in [("half", 0.5), ("remove", 1.0)] + [
        (f"{s}_{k}", d * h) for k, h in enumerate(STEPS) for s, d in (("plus", 1), ("minus", -1))
    ]:
        edits[key] = dict(**final, operation="scale", factor=1 - alpha)
    return edits


def native(engine, ids, spec, base):
    spec = spec.copy()
    if spec["operation"] == "replace":
        src = spec["donor"]
        spec["donor"], _ = donor_value(engine, spec, src["tokens"], src["position"])
    results = []
    for mode in ("full", "none"):
        edit, donor = prepare(engine, ids, spec, len(ids) - 1)
        arrays, info = engine.run(ids, mode, edit)
        results.append((arrays, info, check_edit(edit, donor)))
    a, info, (before, after) = results[0]
    if (
        a["logits"].tobytes() != results[1][0]["logits"].tobytes()
        or (before, after) != results[1][2]
    ):
        raise ArithmeticError("edit observation changed output")
    site, t, layer = spec["site"], spec["position"], spec["layer"]
    idx = (t, layer) if site == PRE else (t, layer, spec["head" if site == MIX else "group"])
    x = base[site][idx]
    match spec["operation"]:
        case "zero":
            y = np.zeros_like(x)
        case "scale":
            y = x * engine.dtype.type(spec["factor"])
        case "add":
            y = x + np.asarray(spec["vector"], dtype=engine.dtype)
        case "replace":
            y = np.frombuffer(donor, engine.dtype)
    if x.tobytes() != before or y.tobytes() != after or a[site][idx].tobytes() != after:
        raise ArithmeticError("operand, owner or post-write bytes")
    if any(v[:t].tobytes() != base[k][:t].tobytes() for k, v in a.items()):
        raise ArithmeticError("edit prefix")
    if site == VALUE:
        for k in ("attention.scores", "attention.probabilities"):
            if not bits(a[k][:, layer], base[k][:, layer]):
                raise ArithmeticError("V changed its own scores")
        changed = np.flatnonzero(np.any(a[MIX][:, layer] != base[MIX][:, layer], axis=(0, 2)))
        if any(h // 2 != idx[2] for h in changed):
            raise ArithmeticError("wrong group")
        # The non-null V treatments are finite, appreciable and target both owners.
        if not bits(x, y) and list(changed) != [2 * idx[2], 2 * idx[2] + 1]:
            raise ArithmeticError("inactive V consumer")
    return a, info, spec


def bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def reference(w, ids, spec):
    site, position = spec["site"], spec["position"]
    owner = (spec["group"],) if site == VALUE else (spec["head"],) if site == MIX else ()
    if spec["operation"] == "replace":
        src = spec["donor"]
        parent = fp64.evaluate(w, src["tokens"])
        donated = parent[site][(src["position"], spec["layer"], *owner)].copy()
    applied = []

    def hook(k, layer, rows):
        if (k, layer) != (site, spec["layer"]):
            return
        target = rows[(position, *owner)]
        if spec["operation"] == "zero":
            target.fill(0.0)
        elif spec["operation"] == "add":
            target += spec["vector"]
        elif spec["operation"] == "scale":
            target *= spec["factor"]
        elif spec["operation"] == "replace":
            target[:] = donated
        else:
            raise ValueError("unrecognized treatment")
        applied.append(k)

    a = fp64.evaluate(w, ids, hook)
    if applied != [site]:
        raise ValueError("missed reference write")
    return a
