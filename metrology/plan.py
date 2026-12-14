"""Finite case and branch inventory. Seeded selection does not use outcomes."""

from metrology.edits import PANEL, treatments
from metrology.oracle import NAMES
from metrology.workload import panel

# C1 absolute comparisons. The scores were the largest excursions on calibration.
LIMITS = dict.fromkeys(NAMES, 1e-12)
LIMITS.update(
    {
        "embedding": 0.0,
        "attention.q": 2e-12,
        "attention.q.rotated": 2e-12,
        "attention.scores": 1e-11,
        "attention.probabilities": 5e-13,
        "final.rms": 2e-12,
        "logits": 5e-12,
    }
)
CONVERGENCE = 1e-48
EFFECT = 4 * LIMITS["logits"]
DEADBAND = dict(strict=2e-5, phase64=2e-5, fp64=EFFECT, r2=EFFECT)
MASS = dict(strict=1e-5, phase64=1e-5, fp64=1e-13, r2=1e-13, mpfr=1e-14)
MP_BASE = {
    "short-00-story",
    "medium-00-story",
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


def inventory(split):
    cases, counts = panel(split)
    items = []
    for case in cases:
        key = case["key"]
        ops = treatments(len(case["tokens"])) if key in PANEL else {}
        branches = [dict(key="base", spec=None, oracle=key in MP_BASE)]
        for label, spec in ops.items():
            branches.append(dict(key=label, spec=spec, oracle=True))
        items.append(dict(**case, branches=branches))
    expected = 49 if split == "calibration" else 162
    names = {x["key"] for x in items}
    if (
        len(items) != expected
        or len(names) != expected
        or not names.issuperset(PANEL)
        or not names.issuperset(MP_BASE)
        or not MP_BASE.issuperset(PANEL)
        or sum(len(c["branches"]) - 1 for c in items) != 105
        or sum(b["oracle"] for c in items for b in c["branches"]) != 118
    ):
        raise ValueError("unaccounted trajectories")
    return items, counts
