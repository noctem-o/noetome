"""One simultaneous write to a named cut, always from a fresh fixed-token run."""

import ctypes as c
import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .engine import PROFILES, Engine
from .model import CHECKPOINT, REVISION, integer, sha, tokens
from .provenance import host, sources, tasks
from .trace import SITES, numerical_digest, select

SITES_EDITABLE = {
    "residual.pre": (None, 1, 64),
    "attention.v": ("group", 4, 8),
    "attention.mix.before_O": ("head", 8, 8),
}
OPERANDS = {"replace": "donor", "zero": None, "add": "vector", "scale": "factor"}


def exact(obj, keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError(f"expected fields {sorted(keys)}")


def fp(x, dtype):
    if type(x) not in (int, float) or not -float(np.finfo(dtype).max) <= x <= float(
        np.finfo(dtype).max
    ):
        raise ValueError(f"expected finite {dtype} operand")
    return float(x)


def address(edit, n, readout):
    if type(edit) is not dict or edit.get("site") not in SITES_EDITABLE:
        raise ValueError("unsupported edit site")
    axis, count, width = SITES_EDITABLE[edit["site"]]
    layer = integer(edit.get("layer"), 5, "layer")
    pos = integer(edit.get("position"), n, "edit position")
    if pos > readout:
        raise ValueError("edit past readout")
    unit = integer(edit.get(axis), count, axis) if axis else -1
    return axis, layer, pos, unit, width


def donor_value(engine, spec, donor_ids, donor_pos):
    """Resolve against an unedited run, owned bytes independent of all scratch."""
    axis, layer, pos, unit, width = address(spec, 512, 511)
    donor_ids = tokens(donor_ids)
    integer(donor_pos, len(donor_ids), "donor position")
    if donor_pos > pos:
        raise ValueError("future donor is outside the causal scope")
    plan = {"layer": layer, "position": donor_pos, "sites": [spec["site"]]}
    if axis:
        plan[axis] = unit
    arrays, _ = engine.run(donor_ids, plan)
    raw = arrays[spec["site"]].tobytes()
    identity = {
        "tokens": donor_ids,
        "position": donor_pos,
        "dtype": engine.dtype.str,
        "shape": [width],
        "sha256": sha(raw),
    }
    if engine.profile != "strict":
        identity["profile"] = engine.profile
    return identity, raw


def prepare(engine, ids, spec, readout):
    axis, layer, pos, unit, width = address(spec, len(ids), readout)
    op = spec.get("operation")
    if op not in OPERANDS:
        raise ValueError("unsupported operation")
    arg = OPERANDS[op]
    exact(
        spec,
        ["site", "layer", "position", "operation"]
        + ([axis] if axis else [])
        + ([arg] if arg else []),
    )
    edit = engine.edit_type(
        SITES.index(spec["site"]), layer, pos, unit, list(OPERANDS).index(op) + 1, width
    )
    donor = None
    if op == "replace":
        wanted = spec["donor"]
        fields = ["tokens", "position", "dtype", "shape", "sha256"]
        exact(wanted, fields if engine.profile == "strict" else fields + ["profile"])
        identity, donor = donor_value(engine, spec, wanted["tokens"], wanted["position"])
        if identity != wanted or type(wanted["shape"][0]) is not int:
            raise ValueError("donor identity, shape or dtype mismatch")
        if (
            type(donor) is not bytes
            or len(donor) != width * engine.dtype.itemsize
            or sha(donor) != wanted["sha256"]
        ):
            raise ValueError("donor alias or mutation at snapshot")
        c.memmove(edit.operand, donor, len(donor))
    if op == "add":
        vector = spec["vector"]
        if type(vector) is not list or len(vector) != width:
            raise ValueError("wrong additive shape")
        edit.operand[:width] = [fp(v, engine.dtype) for v in vector]
    if op == "scale":
        edit.operand[0] = fp(spec["factor"], engine.dtype)
    return edit, donor


def check_edit(edit, donor):
    before = bytes(edit.before)[: edit.dtype.itemsize * edit.width]
    after = bytes(edit.after)[: edit.dtype.itemsize * edit.width]
    if edit.applied != 1:
        raise ValueError("edit not applied exactly once")
    if donor is not None and (
        type(donor) is not bytes or after != donor or bytes(edit.operand)[: len(donor)] != donor
    ):
        raise ValueError("donor alias or mutation")
    for value in (before, after):
        if not np.isfinite(np.frombuffer(value, edit.dtype)).all():
            raise ValueError("nonfinite edit")
    return before, after


def validate(ids, plan):
    ids = tokens(ids)
    if type(plan) is not dict or set(plan) - {
        "fixture",
        "seed",
        "trace",
        "edit",
        "readout",
        "continuation",
    }:
        raise ValueError("invalid measurement plan")
    if plan.get("continuation", False) is not False:
        raise ValueError("readout only")
    if "fixture" in plan and type(plan["fixture"]) is not str:
        raise ValueError("expected a fixture name")
    if "seed" in plan:
        integer(plan["seed"], 2**64, "seed")
    read = plan.get("readout", {"position": len(ids) - 1, "logit_ids": list(range(512))})
    exact(read, ["position", "logit_ids"])
    integer(read["position"], len(ids), "readout position")
    if len(set(tokens(read["logit_ids"]))) != len(read["logit_ids"]):
        raise ValueError("duplicate readout ID")
    selection = select(plan.get("trace", "none"), len(ids))
    return ids, read, selection


def describe(name, arr, axes, stage):
    return {
        "file": name + (".f64" if arr.itemsize == 8 else ".f32"),
        "dtype": arr.dtype.str,
        "byte_order": "little",
        "shape": list(arr.shape),
        "strides_bytes": list(arr.strides),
        "sha256": sha(arr.tobytes()),
        "stage": stage,
        "axes": list(axes),
        "valid_intervals": {k: [r.start, r.stop] for k, r in axes.items()},
        "provenance": "measured",
        "key_domain": "[0,position+1), remainder structural +0" if "key" in axes else None,
    }


def peak_kib():
    # Linux getrusage high-water marks can be inherited across exec.
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run_to(ids, plan, output, engine=None):
    start = time.perf_counter_ns()
    now = datetime.now(timezone.utc).isoformat()
    ids, read, sel = validate(ids, plan)
    engine = Engine() if engine is None else engine
    if engine.profile not in PROFILES:
        raise ValueError("unpublished profile")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    edit = donor = None
    parents = []
    if "edit" in plan:
        edit, donor = prepare(engine, ids, plan["edit"], read["position"])
        if donor is not None:
            parents.append(
                {
                    "role": "immutable donor",
                    "source": plan["edit"]["donor"],
                    "site": plan["edit"]["site"],
                    "layer": edit.layer,
                    "unit": edit.unit,
                }
            )
    before = tasks()
    arrays, stats = engine.run(ids, plan.get("trace", "none"), edit)
    after = tasks()
    if (
        sha(engine.weights.tobytes()) != engine.weights_hash
        or sha(engine.model._image) != CHECKPOINT
    ):
        raise ValueError("changed model during inference")
    entries = {}
    for name, a in arrays.items():
        i = SITES.index(name)
        axes = (
            select("full", len(ids)).axes(i, len(ids))
            if name == "logits"
            else sel.axes(i, len(ids))
        )
        entries[name] = describe(
            name, a, axes, "after write" if edit and i == edit.site else "forward"
        )
        (root / entries[name]["file"]).write_bytes(a.tobytes())
    if edit:
        for key, value in zip(("edit.before", "edit.after"), check_edit(edit, donor)):
            vector = np.frombuffer(value, edit.dtype)
            entries[key] = describe(key, vector, {"channel": range(edit.width)}, key)
            (root / entries[key]["file"]).write_bytes(value)
    row = arrays["logits"][read["position"], read["logit_ids"]]
    aliases = {}
    if "residual.pre" in entries:
        aliases["attention.rms.input"] = {"source": "residual.pre"}
    if "residual.post" in entries and sel.layer in (-1, 4):
        aliases["final.rms.input"] = {"source": "residual.post", "layer": 4}
    meta = {
        "aliases": aliases,
        "query_to_group": [0, 0, 1, 1, 2, 2, 3, 3],
        "format": "noetome.run.v2",
        "dtype": engine.dtype.str,
        "diagnostic_only": engine.profile == "phase64",
        "build": engine.build,
        "python_sources": sources(),
        "weights_payload_sha256": engine.weights_hash,
        "started_utc": now,
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "tokens": ids,
        "seed": plan.get("seed"),
        "request": plan,
        "backend": engine.profile,
        "binary_sha256": engine.binary_hash,
        "phase_sha256": sha(engine.phases().tobytes()),
        "ordered_parents": parents,
        "selection": plan.get("trace", "none"),
        "continuation": False,
        "discarded": ["scratch", "KV cache", "unselected observations"],
        "evidence": "engineered influence" if edit else "observation",
        "readout": dict(read, values=row.tolist()),
        "tensors": entries,
        "numerical_sha256": numerical_digest(arrays),
        "execution": stats,
        "host": host(before, after),
        "elapsed_ns_before_index": time.perf_counter_ns() - start,
        "process_peak_kib": peak_kib(),
    }
    tmp = root / "manifest.tmp"
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp.rename(root / "manifest.json")
    return meta
