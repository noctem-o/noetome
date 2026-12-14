"""Exploratory, reconstructed rotations. The 15-level grid is simulated in FP64."""

import csv
import sys
from pathlib import Path

import numpy as np

from reference import fp64
from scripts.verify import PILOTS, save


def grid(v, r):
    z = v @ r
    step = np.max(np.abs(z), axis=1, keepdims=True) / 7.0
    units = np.divide(z, step, out=np.zeros_like(z), where=step > 0)
    return (np.clip(np.rint(units), -7, 7) * step) @ r.T - v


def match(v, length):
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    if np.any((norm == 0) & (length > 0)):
        raise ValueError("zero direction")
    return v * np.divide(length, norm, out=np.zeros_like(norm), where=norm > 0)


def rank(x):
    if len(np.unique(x)) != len(x):
        raise ValueError("rank tie requires explicit handling")
    return np.argsort(np.argsort(x))


def measure(weights, ids, block, group, perturbation, original, pair):
    def hook(site, level, x):
        if site == "attention.v" and level == block:
            x[:, group] += perturbation

    changed = fp64.evaluate(weights, ids, hook)["logits"][-1]
    delta = changed - original
    return (
        np.linalg.norm(delta),
        np.linalg.norm(delta - delta.mean()),
        abs(delta[pair[0]] - delta[pair[1]]),
        int(changed.argmax() != pair[0]),
    )


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    q = np.random.default_rng(260032007)
    noise = np.random.default_rng(260032008)
    rotations = np.stack([np.eye(8)] + [np.linalg.qr(q.normal(size=(8, 8)))[0] for _ in range(31)])
    np.save(root / "rotations.npy", rotations)
    projector = np.diag([1.0] + [0.0] * 7)
    w = fp64.weights()
    transport = []
    rows = []
    methods = ("grid", "matched", "noise")
    for prompt, ids in enumerate(PILOTS):
        base = fp64.evaluate(w, ids)
        final = base["logits"][-1]
        pair = np.argsort(-final, kind="stable")[:2]
        for block in range(5):
            y = base["attention.mix.before_O"][-1, block, 0]
            for j, r in enumerate(rotations):
                back = y @ r @ r.T
                carried = y @ r @ (r.T @ projector @ r) @ r.T
                fixed = y @ r @ projector @ r.T
                transport.append(
                    (
                        prompt,
                        block,
                        j,
                        max(abs(back - y)),
                        max(abs(carried - y @ projector)),
                        max(abs(fixed - y @ projector)),
                    )
                )
            for group in range(4):
                v = base["attention.v"][:, block, group]
                target = np.linalg.norm(grid(v, rotations[0]), axis=1, keepdims=True)
                for j, r in enumerate(rotations):
                    e = grid(v, r)
                    changes = [e]
                    if j:
                        changes.extend([match(e, target), match(noise.normal(size=v.shape), target)])
                    for method, perturbation in zip(methods, changes):
                        response = measure(w, ids, block, group, perturbation, final, pair)
                        rows.append((prompt, block, group, j, method, *response))
        print("measured prompt", prompt, flush=True)
    with (root / "effects.csv").open("x") as f:
        output = csv.writer(f)
        output.writerow("pilot,layer,group,grid,method,raw,centred,margin,changed_winner".split(","))
        output.writerows(rows)
    with (root / "transport.csv").open("x") as f:
        output = csv.writer(f)
        output.writerow("pilot,layer,grid,roundtrip,transported,fixed".split(","))
        output.writerows(transport)
    array = np.array(transport)
    if np.max(array[:, 3:5]) > 1.0e-12:
        raise ArithmeticError("transport control")
    out = {
        "seed_qr": 260032007,
        "seed_noise": 260032008,
        "checks": len(transport),
        "worst_roundtrip": float(array[:, 3].max()),
        "worst_transport": float(array[:, 4].max()),
        "median_fixed_error": float(np.median(array[array[:, 2] > 0, 5])),
    }
    grid_rows = np.array([row[5:] for row in rows if row[4] == "grid"]).reshape(8, 20, 32, 4)
    identity = grid_rows.mean(axis=0)[:, 0]
    for k, measure_name in enumerate(("raw", "centred", "margin")):
        order = rank(identity[:, k])
        top = int(order.argmax())
        out[measure_name] = {"identity_top": [top // 4, top % 4]}
        for method in methods:
            y = np.array([row[5:] for row in rows if row[4] == method and row[3] != 0])
            new = y.reshape(8, 20, 31, 4).mean(axis=0)[:, :, k]
            ranks = np.array([rank(new[:, j]) for j in range(31)])
            rhos = [float(np.corrcoef(order, r)[0, 1]) for r in ranks]
            out[measure_name][method] = {
                "median_rho": float(np.median(rhos)),
                "same_top": int(np.count_nonzero(ranks.argmax(axis=1) == top)),
                "rho": rhos,
            }
    out.update(
        grid_cases=8 * 20 * 32,
        all_cases=len(rows),
        grid_winner_changes=int(grid_rows[:, :, :, 3].sum()),
    )
    save(root / "summary.json", out)
    print(
        "raw",
        out["raw"]["grid"]["median_rho"],
        "retained",
        out["raw"]["grid"]["same_top"],
        "winner changes",
        out["grid_winner_changes"],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
