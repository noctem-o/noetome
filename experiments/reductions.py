"""Exact same-operand isolation of the final-position O projection terms."""

import csv
import ctypes as c
import sys
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from noetome.compare import first_difference
from noetome.engine import Engine
from reference import fp64
from scripts.verify import PILOTS, save


def single(number):
    if not number:
        return Q()
    power = abs(number.numerator).bit_length() - number.denominator.bit_length()
    if abs(number) < Q(2) ** power:
        power -= 1
    quantum = Q(2) ** max(power - 23, -149)
    return quantum * round(number / quantum)


def checked_dot(engine):
    fn = engine.lib.nt_dot
    fn.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
    fn.restype = c.c_float
    return fn


def check(fwd, rev, x, y):
    exact = [Q(float(a)) * Q(float(b)) for a, b in zip(x, y, strict=True)]
    total = sum(exact)
    products = [single(v) for v in exact]
    separate = fused = reverse = Q()
    first = None
    for j, p in enumerate(products):
        separate = single(separate + p)
        fused = single(fused + exact[j])
        if separate != fused and first is None:
            first = j
        if fwd(x.ctypes.data, y.ctypes.data, j + 1) != float(separate):
            raise ArithmeticError(f"forward prefix {j}")
    for p in reversed(products):
        reverse = single(reverse + p)
    if rev(x.ctypes.data, y.ctypes.data, 64) != float(reverse):
        raise ArithmeticError("reverse final")
    bound = Q(64, 2**24 - 64) * sum(map(abs, exact))
    errors = [abs(value - total) for value in (separate, reverse, fused)]
    if max(errors) > bound:
        raise ArithmeticError("gamma bound")
    return [float(v) for v in (total, separate, reverse, fused, *errors, bound)] + [first]


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    weights = fp64.weights()
    strict = Engine()
    backward = Engine(profile="reverse")
    fwd, rev = checked_dot(strict), checked_dot(backward)
    rows = []
    changes = []
    for i, ids in enumerate(PILOTS):
        base = fp64.evaluate(weights, ids)
        a, _ = strict.run(ids, "full")
        b, _ = backward.run(ids, "full")
        changes.append(first_difference(b, a))
        for layer in range(5):
            x = base["attention.mix.before_O"][-1, layer].reshape(64).astype("f")
            matrix = fp64.block_weights(weights, layer)["attention.wo"].astype("f")
            for j, y in enumerate(matrix):
                rows.append([i, layer, j] + check(fwd, rev, x, y))
    with (root / "accum.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "pilot,layer,row,exact,forward,reverse,simulated_fused,"
                "forward_error,reverse_error,fused_error,bound,first_fused_divergence"
            ).split(",")
        )
        writer.writerows(rows)
    table = np.array([r[:-1] for r in rows])
    s = dict(
        dots=len(rows),
        forward_prefixes=len(rows) * 64,
        reverse_diff=int(np.count_nonzero(table[:, 4] != table[:, 5])),
        fused_diff=int(np.count_nonzero(table[:, 4] != table[:, 6])),
        fused_closer=int(np.count_nonzero(table[:, 7] > table[:, 9])),
        fused_farther=int(np.count_nonzero(table[:, 7] < table[:, 9])),
        tied=int(np.count_nonzero(table[:, 7] == table[:, 9])),
        worst_absolute=table[:, 7:10].max(axis=0).tolist(),
        max_fraction_bound=float((table[:, 7:10].max(axis=1) / table[:, 10]).max()),
        first_reverse_cut=changes,
    )
    save(root / "summary.json", s)
    print({k: v for k, v in s.items() if k != "first_reverse_cut"})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
