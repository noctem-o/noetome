"""Finite case and branch inventory. Seeded selection does not use outcomes."""

from metrology.edits import PANEL, treatments
from metrology.oracle import NAMES
from metrology.workload import panel

LIMITS = {k: 1e-11 for k in NAMES}
LIMITS["embedding"] = 0.0
CONVERGENCE = 1e-48
EFFECT = 4e-11
DEADBAND = dict(strict=2e-5, phase64=2e-5, fp64=4e-11, r2=4e-11)
MASS = dict(strict=1e-5, phase64=1e-5, fp64=1e-13, r2=1e-13, mpfr=1e-14)
MP_BASE = {
    "short-00-story",
    "prefix-00-story",
    "prefix-00-shuffle",
    "prefix-00-uniform",
    "sensitive-0",
    "constant",
    "boundary-1",
    "boundary-2",
    "boundary-31",
    "boundary-127",
    "boundary-511",
    "boundary-512",
}
MP_EDITS = {
    "boundary-31": list(treatments(31)),
    "short-00-story": ["remove", "v_replace", "plus_2", "outside"],
    "prefix-00-story": ["v_add", "remove"],
    "sensitive-0": ["pre_zero"],
}


def inventory(split):
    cases, counts = panel(split)
    items = []
    for case in cases:
        key = case["key"]
        ops = treatments(len(case["tokens"])) if key in PANEL else {}
        branches = [dict(key="base", spec=None, oracle=key in MP_BASE)]
        for label, spec in ops.items():
            branches.append(dict(key=label, spec=spec, oracle=label in MP_EDITS.get(key, ())))
        items.append(dict(**case, branches=branches))
    expected = 49 if split == "calibration" else 162
    names = {x["key"] for x in items}
    if (
        len(items) != expected
        or len(names) != expected
        or not names.issuperset(PANEL)
        or not names.issuperset(MP_BASE)
        or not MP_BASE.issuperset(MP_EDITS)
        or sum(b["oracle"] for c in items for b in c["branches"])
        != len(MP_BASE) + sum(map(len, MP_EDITS.values()))
    ):
        raise ValueError("unaccounted trajectories")
    return items, counts
