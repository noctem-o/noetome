"""Compact reproducible audit checks for NOETOME-001D.

Does not modify repository state or write sealed tensors.
Run from repository root with built binaries (`make fetch all && make -C metrology all`):
    python results/001d/reconcile_audit.py
Optionally reconcile a local private C1 confirmation output & report directory:
    python results/001d/reconcile_audit.py --c1-dir /path/to/c1_confirmation --report-dir /path/to/c1_report
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def check_nearest_rank_domains() -> dict:
    sizes = set()
    for t in (1, 2, 8, 31, 127, 255, 511, 512):
        for w in (64, 320, 160, 860, 512):
            sizes.add(t * w)
        sizes.add(40 * t * (t + 1) // 2)
    mismatches = 0
    for n in sorted(sizes):
        for q_num, q_den, q_f in ((1, 2, 0.50), (99, 100, 0.99)):
            idx_f = math.ceil(q_f * n) - 1
            idx_e = (q_num * n + q_den - 1) // q_den - 1
            if idx_f != idx_e:
                mismatches += 1
    return {"checked_sizes": len(sizes), "float_vs_exact_ceil_disagreements": mismatches}


def check_decimal100_and_weights(repo: Path) -> dict:
    sys.path.insert(0, str(repo))
    from metrology import oracle
    from noetome.engine import Engine
    from reference import fp64

    tokens = [1, 42, 310]
    raw_bin = np.frombuffer(
        (repo / "data/stories260K.bin").read_bytes(), dtype="<f4", offset=28, count=260032
    )
    pt_w = fp64.weights()
    parts = [
        pt_w["tok_embeddings.weight"].ravel(),
        np.concatenate([pt_w[f"layers.{l}.attention_norm.weight"].ravel() for l in range(5)]),
        np.concatenate([pt_w[f"layers.{l}.attention.wq.weight"].ravel() for l in range(5)]),
        np.concatenate([pt_w[f"layers.{l}.attention.wk.weight"].ravel() for l in range(5)]),
        np.concatenate([pt_w[f"layers.{l}.attention.wv.weight"].ravel() for l in range(5)]),
        np.concatenate([pt_w[f"layers.{l}.attention.wo.weight"].ravel() for l in range(5)]),
        np.concatenate([pt_w[f"layers.{l}.ffn_norm.weight"].ravel() for l in range(5)]),
        np.concatenate([pt_w[f"layers.{l}.feed_forward.w1.weight"].ravel() for l in range(5)]),
        np.concatenate([pt_w[f"layers.{l}.feed_forward.w2.weight"].ravel() for l in range(5)]),
        np.concatenate([pt_w[f"layers.{l}.feed_forward.w3.weight"].ravel() for l in range(5)]),
        pt_w["norm.weight"].ravel(),
    ]
    exact_weights = bool(np.array_equal(raw_bin.astype(np.float64), np.concatenate(parts)))

    eng64 = Engine(profile="fp64")
    a64, _ = eng64.run(tokens, "full")
    ar2 = fp64.evaluate(pt_w, tokens)
    top2 = sorted(range(512), key=lambda j: -float(ar2["logits"][-1, j]))[:2]
    hi, _, _, mp = oracle.evaluate(tokens, top2)

    with localcontext() as ctx:
        ctx.prec = 100
        eps = Decimal("1e-5")

        def d(val) -> Decimal:
            return Decimal.from_float(float(val))

        def vec(arr):
            return [d(v) for v in arr]

        def mat(arr):
            return [vec(row) for row in arr]

        def matvec(m, x):
            return [sum((w * xi for w, xi in zip(row, x)), Decimal(0)) for row in m]

        def rmsnorm(x, g):
            ms = sum((v * v for v in x), Decimal(0)) / Decimal(len(x))
            inv = Decimal(1) / (ms + eps).sqrt()
            return [v * inv * gi for v, gi in zip(x, g)]

        emb = mat(pt_w["tok_embeddings.weight"])
        x = [emb[t][:] for t in tokens]
        n_tok = len(tokens)
        k_caches = [[] for _ in range(5)]
        v_caches = [[] for _ in range(5)]
        for layer in range(5):
            an = vec(pt_w[f"layers.{layer}.attention_norm.weight"])
            wq = mat(pt_w[f"layers.{layer}.attention.wq.weight"])
            wk = mat(pt_w[f"layers.{layer}.attention.wk.weight"])
            wv = mat(pt_w[f"layers.{layer}.attention.wv.weight"])
            wo = mat(pt_w[f"layers.{layer}.attention.wo.weight"])
            fn = vec(pt_w[f"layers.{layer}.ffn_norm.weight"])
            w1 = mat(pt_w[f"layers.{layer}.feed_forward.w1.weight"])
            w2 = mat(pt_w[f"layers.{layer}.feed_forward.w2.weight"])
            w3 = mat(pt_w[f"layers.{layer}.feed_forward.w3.weight"])
            for pos in range(n_tok):
                xb = rmsnorm(x[pos], an)
                q = matvec(wq, xb)
                k = matvec(wk, xb)
                v = matvec(wv, xb)
                for h in range(8):
                    for pair in range(0, 8, 2):
                        ang = Decimal(pos) * (Decimal(10000) ** (-Decimal(pair) / Decimal(8)))
                        c = Decimal(math.cos(float(ang)))
                        # Compute high-precision cos/sin via Taylor series at Decimal(100)
                        ang_sq = -ang * ang
                        s = ang
                        c = Decimal(1)
                        term_c = Decimal(1)
                        term_s = ang
                        for m in range(1, 55):
                            term_c = term_c * ang_sq / Decimal((2 * m - 1) * (2 * m))
                            term_s = term_s * ang_sq / Decimal((2 * m) * (2 * m + 1))
                            c += term_c
                            s += term_s
                        i0 = h * 8 + pair
                        q0, q1 = q[i0], q[i0 + 1]
                        q[i0] = q0 * c - q1 * s
                        q[i0 + 1] = q0 * s + q1 * c
                        if h < 4:
                            k0, k1 = k[i0], k[i0 + 1]
                            k[i0] = k0 * c - k1 * s
                            k[i0 + 1] = k0 * s + k1 * c
                k_caches[layer].append(k)
                v_caches[layer].append(v)
                mix = []
                scale = Decimal(8).sqrt()
                for h in range(8):
                    g = h // 2
                    qh = q[h * 8 : (h + 1) * 8]
                    scores = [
                        sum((qh[j] * k_caches[layer][t2][g * 8 + j] for j in range(8)), Decimal(0)) / scale
                        for t2 in range(pos + 1)
                    ]
                    mx = max(scores)
                    exps = [(sc - mx).exp() for sc in scores]
                    denom = sum(exps, Decimal(0))
                    probs = [e / denom for e in exps]
                    for j in range(8):
                        mix.append(sum((probs[t2] * v_caches[layer][t2][g * 8 + j] for t2 in range(pos + 1)), Decimal(0)))
                x[pos] = [xi + oi for xi, oi in zip(x[pos], matvec(wo, mix))]
                ff = rmsnorm(x[pos], fn)
                h1 = matvec(w1, ff)
                h3 = matvec(w3, ff)
                sig = [z / (Decimal(1) + (-z).exp()) for z in h1]
                prod = [a * b for a, b in zip(sig, h3)]
                x[pos] = [xi + fi for xi, fi in zip(x[pos], matvec(w2, prod))]
        fnorm = vec(pt_w["norm.weight"])
        final = rmsnorm(x[-1], fnorm)
        logits_last = matvec(emb, final)
        dec_200 = max(abs(logits_last[tid] - Decimal(str(s))) for tid, s in zip(top2, mp["p200"]))
        dec_256 = max(abs(logits_last[tid] - Decimal(str(s))) for tid, s in zip(top2, mp["p256"]))
        fp64_last_err = float(np.max(np.abs(np.array([float(v) for v in logits_last]) - a64["logits"][-1])))
        r2_last_err = float(np.max(np.abs(np.array([float(v) for v in logits_last]) - ar2["logits"][-1])))
        hi_last_err = float(np.max(np.abs(np.array([float(v) for v in logits_last]) - hi["logits"][-1])))
    return {
        "exact_weights_260032": exact_weights,
        "dec100_vs_mp200_max": str(dec_200),
        "dec100_vs_mp256_max": str(dec_256),
        "dec100_vs_fp64_last_max": fp64_last_err,
        "dec100_vs_r2_last_max": r2_last_err,
        "dec100_vs_hi_last_max": hi_last_err,
    }


def reconcile_c1(c1_dir: Path, report_dir: Path | None) -> dict:
    manifest = json.loads((c1_dir / "manifest.json").read_text())
    index = json.loads((c1_dir / "index.json").read_text())
    branches = [(c, b, f"{c['key']}/{b['key']}") for c in manifest["cases"] for b in c["branches"]]
    raw_effects = {}
    strict_v1, phase_v1 = 0, 0
    for c, b, lbl in branches:
        rec = json.loads((c1_dir / lbl / "record.json").read_text())
        assert sha256_file(c1_dir / lbl / "record.json") == index["branches"][lbl]["sha256"], lbl
        assert sha256_file(c1_dir / lbl / "raw.npz") == rec["raw_sha256"], lbl
        assert rec["status"] == "PASS", lbl
        strict_v1 += rec["results"]["strict_r2"]["over"]
        phase_v1 += rec["results"]["phase64_r2"]["over"]
        if b["spec"] is not None:
            raw_effects[lbl] = rec["effect"]
    result = {
        "branches": len(branches),
        "strict_v1_over": strict_v1,
        "phase64_v1_over": phase_v1,
    }
    if report_dir is not None and (report_dir / "effects.csv").exists():
        rows = list(csv.DictReader((report_dir / "effects.csv").open()))
        mismatches = []
        by_case = defaultdict(dict)
        for lbl, eff in raw_effects.items():
            ck, bk = lbl.split("/")
            by_case[ck][bk] = eff
        for row in rows:
            lbl = f"{row['case']}/{row['branch']}"
            if float(row["fp64_delta"]) != raw_effects[lbl]["estimates"]["fp64"]["delta"]:
                mismatches.append(lbl)
        corrected_h2m30 = {}
        for ck, d in sorted(by_case.items()):
            if "plus_2" in d and "minus_2" in d:
                h = 2**-30
                a = d["plus_2"]["estimates"]["fp64"]["delta"]
                b = d["minus_2"]["estimates"]["fp64"]["delta"]
                corrected_h2m30[ck] = [float(f"{(a - b) / (2 * h):.8g}"), float(f"{(a + b) / (h * h):.8g}")]
        result["fp64_delta_csv_collisions"] = mismatches
        result["corrected_h2m30_fp64"] = corrected_h2m30
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--c1-dir", type=Path)
    ap.add_argument("--report-dir", type=Path)
    args = ap.parse_args()

    out = {"nearest_rank": check_nearest_rank_domains()}
    if (args.repo / "build/oracle").exists() and (args.repo / "data/stories260K.bin").exists():
        out["decimal100_oracle"] = check_decimal100_and_weights(args.repo)
    if args.c1_dir:
        out["c1_reconciliation"] = reconcile_c1(args.c1_dir, args.report_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
