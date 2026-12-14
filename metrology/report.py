"""Generate compact author receipts from the complete private measurement inventory."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from metrology.recheck import SHAPES, digest, inputs, inventory, read, require

BAND = 1.0e-8
BOOTSTRAP = 260032301


def clean(x):
    return float(f"{x:.8g}")


def triple(x):
    return [clean(z) for z in np.quantile(x, [0, 0.5, 1])]


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def coordinate(r):
    return r["site"] + "[" + ",".join(map(str, r["index"])) + "]" if r else None


def worse(stats):
    return max(stats["sites"].items(), key=lambda kv: kv[1]["max"])


def diagnostic(case, branch, r):
    base = r["results"]
    strict = base["strict_r2"]
    phase = base["phase64_r2"]
    logit = strict["sites"]["logits"]
    p = phase["sites"]["logits"]
    row = dict(
        case=case["key"],
        branch=branch["key"],
        length=len(case["tokens"]),
        record=case.get("record"),
        status=r["status"],
        mpfr=branch["oracle"],
    )
    if branch["spec"] is None:
        if case["arm"] == "story":
            row["source_sha256"] = case["text_sha256"]
            row["original_length"] = case["original_length"]
        row["tokens_sha256_int32le"] = hashlib.sha256(
            np.array(case["tokens"], "<i4").tobytes()
        ).hexdigest()
    row.update(
        strict_over=strict["over"],
        phase_over=phase["over"],
        strict_rms=logit["rms"],
        phase_rms=p["rms"],
        strict_max=logit["max"],
        phase_max=p["max"],
        signed_at_max=logit["worst"]["signed"],
        strict_p50=logit["p50"],
        strict_p99=logit["p99"],
        first_rounded=coordinate(strict["first"].get("rounded")),
        first_alarm=coordinate(strict["first"].get("material")),
        first_v1=coordinate(strict["first"].get("mandatory")),
        phase_first_v1=coordinate(phase["first"].get("mandatory")),
        ranks=r["ranks"]["strict"]["changed_slots"],
        winners=len(r["ranks"]["strict"]["changes"]),
        unresolved=r["ranks"]["strict"]["unresolved_rows"],
    )
    for k in ("fp64_r2", "fp64_mp", "r2_mp", "convergence"):
        if k not in base:
            continue
        name, obs = worse(base[k])
        row[k + "_max"] = obs["max"]
        row[k + "_where"] = coordinate(
            dict(site=name, index=obs["index"] if k == "convergence" else obs["worst"]["index"])
        )
        row[k + "_over"] = base[k]["over"]
        row[k + "_first"] = coordinate(base[k]["first"].get("material"))
        if k != "convergence":
            row[k + "_tenth"] = coordinate(base[k]["first"].get("tenth"))
    return row


def effect_row(case, branch, r):
    q = r["effect"]
    x, y = r["pair"]
    row = dict(case=case["key"], branch=branch["key"], id_a=x, id_b=y)
    for k in ("strict", "phase64", "fp64", "r2"):
        a = q["estimates"][k]
        row.update(
            {k + "_" + z: a[z] for z in ("m0", "m1", "delta", "absolute", "sign", "rank_slots")}
        )
        row[k + "_rank_a"], row[k + "_rank_b"] = a["pair_ranks"]
        row[k + "_winner"] = a["top_after"][0]
        if k != "fp64":
            contrast = q["contrasts"][k]
            row[k + "_E"] = contrast["E"]
            row[k + "_abs_E"] = contrast["absolute"]
            row[k + "_max_logit_E"] = contrast["all_logits_abs"][-1]
            row[k + "_signed_peak_E"] = contrast.get("signed_at_max")
            row[k + "_peak_E_index"] = ",".join(map(str, contrast["max_index"]))
        if "oracle_logits" in q:
            row[k + "_max_logit_MP"] = q["oracle_logits"][k]["maximum"]
    row["fp64_cancellation"] = q["estimates"]["fp64"]["cancellation"]
    row["strict_baseline_error"] = q["contrasts"]["strict"]["baseline_error"]
    row["strict_edited_error"] = q["contrasts"]["strict"]["edited_error"]
    if "realized" in q:
        realized = q["realized"]
        row["requested_factor"] = branch["spec"]["factor"]
        row["realized_factor"] = realized["factor"]
        row["realized_fp64_delta"] = realized["fp64_delta"]
        row["dose_component"] = realized["dose_component"]
        row["arithmetic_component"] = realized["arithmetic_component"]
    if "mpfr" in q:
        row.update({"mp_" + k: v for k, v in q["mpfr"].items()})
    return row


def paired(rows):
    # Stratified resampling of independent *indices* into the selected story units.
    # This describes sensitivity to those units, without assuming independent tokens.
    families = defaultdict(dict)
    for row in rows:
        k, arm = row["case"].rsplit("-", 1) if "-" in row["case"] else ("", "")
        if arm in ("story", "shuffle", "uniform"):
            families[k][arm] = row
    names = sorted(families)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP))
    result = {}
    for subset, labels in (
        ("all", names),
        ("prefix", [k for k in names if k.startswith("prefix")]),
        ("complete", [k for k in names if not k.startswith("prefix")]),
    ):
        result[subset] = {}
        strata = sorted({k.split("-")[0] for k in labels})
        idx = np.concatenate(
            [
                rng.choice(
                    [i for i, k in enumerate(labels) if k.startswith(tag + "-")],
                    size=(10000, sum(k.startswith(tag + "-") for k in labels)),
                )
                for tag in strata
            ],
            axis=1,
        )

        def values(arm, metric):
            return np.array([families[k][arm][metric] for k in labels])

        story = values("story", "strict_rms")
        tests = {
            "story_minus_shuffle": story - values("shuffle", "strict_rms"),
            "story_minus_uniform": story - values("uniform", "strict_rms"),
            "shuffle_minus_uniform": values("shuffle", "strict_rms")
            - values("uniform", "strict_rms"),
        }
        for arm in ("story", "shuffle", "uniform"):
            tests[arm + "_phase_minus_strict"] = values(arm, "phase_rms") - values(
                arm, "strict_rms"
            )
        for label, d in tests.items():
            low, high = np.quantile(np.median(d[idx], axis=1), [0.025, 0.975])
            decision = (
                "higher"
                if low > BAND
                else "lower"
                if high < -BAND
                else "null"
                if low >= -BAND and high <= BAND
                else "inconclusive"
            )
            result[subset][label] = dict(
                n=len(d),
                up=int((d > BAND).sum()),
                down=int((d < -BAND).sum()),
                flat=int((abs(d) <= BAND).sum()),
                median=clean(np.median(d)),
                interval=[clean(low), clean(high)],
                outcome=decision,
            )
    return result


def pooled(xs):
    a = np.sum(xs, axis=0, dtype=np.float64)
    return [[int(n), clean(np.sqrt(s / n)) if n else None] for n, s in a]


def states(entries):
    out = {}
    for key in ("strict_r2", "phase64_r2", "fp64_r2", "fp64_mp", "r2_mp", "convergence"):
        rows = {label: r["results"][key] for label, r in entries.items() if key in r["results"]}
        if not rows:
            continue
        stats = {}
        for name in SHAPES:
            observations = {k: r["sites"][name] for k, r in rows.items()}
            case, top = max(observations.items(), key=lambda kv: kv[1]["max"])
            count = sum(r["n"] for r in observations.values())
            idx = top["index"] if key == "convergence" else top["worst"]["index"]
            r = dict(
                count=count,
                max=top["max"],
                case=case,
                index=idx,
                over=sum(o["over"] for o in observations.values()),
                rms=clean(
                    np.sqrt(sum(o["n"] * o["rms"] ** 2 for o in observations.values()) / count)
                ),
                median_case_p50=clean(np.median([o["p50"] for o in observations.values()])),
                max_case_p99=clean(max(o["p99"] for o in observations.values())),
            )
            if key != "convergence":
                r["signed"] = top["worst"]["signed"]
                r["worst_criterion"] = top.get("worst_criterion", "max_abs")
                if all("max_excess" in o for o in observations.values()):
                    ex_case, ex_top = max(
                        observations.items(), key=lambda kv: kv[1]["max_excess"]["excess"]
                    )
                    r["max_excess"] = dict(available=True, case=ex_case, **ex_top["max_excess"])
                else:
                    r["max_excess"] = dict(
                        available=False, reason="not_recorded_in_historical_archive"
                    )
            stats[name] = r
        out[key] = dict(
            trajectories=len(rows),
            entries=sum(v["count"] for v in stats.values()),
            max=max(v["max"] for v in stats.values()),
            over=sum(v["over"] for v in rows.values()),
            sites=stats,
        )
    return out


def strata(baselines):
    items = [v["results"]["strict_r2"]["sites"] for v in baselines]
    out = {}
    for site in SHAPES:
        out[site] = {
            k: pooled([r[site][k] for r in items])
            for k in ("layer", "position", "magnitude")
            if items[0][site][k]
        }
    return out


def mechanism(bases):
    q = [r["mechanisms"] for r in bases]
    # The independent mathematical path has already verified these binary32 gains.
    raw = Path("data/stories260K.bin").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest()
        == "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
        "gains",
    )
    gain = np.abs(np.frombuffer(raw, "<f4", count=64, offset=1039900).astype(float))

    def corr(left, right):
        return clean(np.corrcoef(left, right)[0, 1])

    inp = np.sqrt(np.sum([x["norm"]["input_sse"] for x in q], axis=0))
    out = np.sqrt(np.sum([x["norm"]["output_sse"] for x in q], axis=0))
    count = sum(x["results"]["strict_r2"]["sites"]["final.rms"]["n"] for x in bases)
    parts = {
        k: clean(np.sqrt(sum(x["norm"]["parts_sse"][k] for x in q) / count))
        for k in ("input", "scale", "local")
    }
    dots = [x["dot"] for x in q]
    tiny = [x["tiny_positive"] for x in q if "tiny_positive" in x]
    attn = pooled([[[a["rows"], a["sse"]] for a in x["attention"]] for x in q])
    return dict(
        gain_pearson_input=corr(gain, inp),
        gain_pearson_output=corr(gain, out),
        peak_gain=int(gain.argmax()),
        peak_output=int(out.argmax()),
        rms_parts=parts,
        closure=max(x["norm"]["closure"] for x in q),
        lost_probabilities=sum(x["lost"] for x in q),
        tiny_positive_log_error=dict(
            count=sum(x["n"] for x in tiny),
            max=max((x["max"] for x in tiny), default=None),
            rms=clean(np.sqrt(sum(x["sse"] for x in tiny) / sum(x["n"] for x in tiny)))
            if any(x["n"] for x in tiny)
            else None,
        ),
        attention=attn,
        peak_dot_condition=triple(
            [x["cancellation"] for x in dots if x["cancellation"] is not None]
        ),
        peak_local_abs=triple([abs(x["local"]) for x in dots]),
        peak_propagated_abs=triple([abs(x["propagated"]) for x in dots]),
    )


def by_group(groups):
    result = {}
    for group, rows in groups.items():
        result[group] = dict(
            n=len(rows),
            strict_over=sum(r["strict_over"] for r in rows),
            strict_strings=sum(int(r["strict_over"] > 0) for r in rows),
            phase_over=sum(r["phase_over"] for r in rows),
            phase_strings=sum(int(r["phase_over"] > 0) for r in rows),
            lower=sum(int(r["phase_rms"] < r["strict_rms"]) for r in rows),
            equal=sum(int(r["phase_rms"] == r["strict_rms"]) for r in rows),
            higher=sum(int(r["phase_rms"] > r["strict_rms"]) for r in rows),
            strict_rms=triple([r["strict_rms"] for r in rows]),
            phase_rms=triple([r["phase_rms"] for r in rows]),
            strict_max=max(r["strict_max"] for r in rows),
            phase_max=max(r["phase_max"] for r in rows),
        )
    return result


def responses(rows, bands):
    # A resolved FP64 signal is counted even when an FP32 reading abstains.
    result = {}
    ctrls = {"unit", "outside", "add_zero"}
    signals = [r for r in rows if r["branch"] not in ctrls]
    result["controls"] = len(rows) - len(signals)
    result["signals"] = len(signals)
    result["max_mp_error"] = {
        k: max(abs(x["mp_" + k + "_minus_mp"]) for x in rows if "mp_delta" in x)
        for k in ("fp64", "strict", "phase64", "r2")
    }
    result["max_mp_change"] = max(x["mp_convergence"] for x in rows if "mp_delta" in x)
    result["mp_effects"] = sum(int("mp_delta" in x) for x in rows)
    if all("strict_max_logit_MP" in r for r in rows):
        result["max_mp_logit_effect_error"] = {
            k: max(r[k + "_max_logit_MP"] for r in rows)
            for k in ("strict", "phase64", "fp64", "r2")
        }
        result["mp_resolved"] = sum(abs(r["mp_delta"]) > bands["fp64"] for r in signals)
        result["mp_nonzero"] = sum(r["mp_delta"] != 0 for r in signals)
        result["mp_null_controls"] = sum(r["mp_delta"] == 0 and r["branch"] in ctrls for r in rows)
    result["rank_changes"] = {
        k: dict(
            changed_winner=sum(x[k + "_winner"] != x["id_a"] for x in signals),
            disagreement_with_native=sum(x[k + "_winner"] != x["fp64_winner"] for x in signals),
            slots=sum(x[k + "_rank_slots"] for x in signals),
        )
        for k in ("strict", "phase64", "fp64", "r2")
    }
    for k in ("strict", "phase64"):
        resolved = [x for x in signals if abs(x["fp64_delta"]) > bands["fp64"]]
        coarse = [x for x in resolved if abs(x["fp64_delta"]) > 2 * bands[k]]

        def categories(pool):
            return dict(
                Counter(
                    "unresolved"
                    if x[k + "_sign"] == "unresolved"
                    else "correct"
                    if x[k + "_sign"] == x["fp64_sign"]
                    else "wrong"
                    for x in pool
                )
            )

        def all_pass(pool, test):
            return "UNTESTED" if not pool else "PASS" if all(test(row) for row in pool) else "FAIL"

        def agrees(x):
            return x[k + "_sign"] == x["fp64_sign"]

        joint = [x for x in resolved if x[k + "_sign"] != "unresolved"]
        result[k] = dict(
            claims=dict(
                complete_signs=all_pass(resolved, agrees),
                joint_signs=all_pass(joint, agrees),
                coarse_signs=all_pass(coarse, agrees),
                empirical_ceiling=all_pass(signals, lambda x: x[k + "_abs_E"] <= bands[k]),
            ),
            jointly_resolved=len(joint),
            over_empirical_ceiling=sum(x[k + "_abs_E"] > bands[k] for x in signals),
            abs_E=triple([x[k + "_abs_E"] for x in signals]),
            resolved_fp64=len(resolved),
            agreement=categories(resolved),
            coarse_n=len(coarse),
            coarse=categories(coarse),
            raw_opposite=sum(int(x["fp64_delta"] * x[k + "_delta"] < 0) for x in resolved),
            raw_zero=sum(int(x[k + "_delta"] == 0.0) for x in resolved),
            by_type={
                name: triple([x[k + "_abs_E"] for x in rows if x["branch"] == name])
                for name in sorted({x["branch"] for x in rows})
            },
        )
    slopes = {}
    for case in sorted({x["case"] for x in signals}):
        treatment = {x["branch"]: x for x in signals if x["case"] == case}
        series = []
        for i, h in enumerate((2**-10, 2**-20, 2**-30)):
            item = dict(h=h)
            for k in ("strict", "phase64", "fp64", "r2"):
                a, b = (treatment[f"{sign}_{i}"][k + "_delta"] for sign in ("plus", "minus"))
                item[k] = [clean((a - b) / (2 * h)), clean((a + b) / (h * h))]
            plus, minus = treatment[f"plus_{i}"], treatment[f"minus_{i}"]
            if "realized_fp64_delta" in plus or "realized_fp64_delta" in minus:
                ra = plus.get("realized_fp64_delta", plus["fp64_delta"])
                rb = minus.get("realized_fp64_delta", minus["fp64_delta"])
                item["fp64_realized"] = [clean((ra - rb) / (2 * h)), clean((ra + rb) / (h * h))]
            if "mp_decimal" in plus and "mp_decimal" in minus:
                with localcontext() as ctx:
                    ctx.prec = 96
                    step = Decimal.from_float(h)
                    for field, label in (("mp_decimal", "mpfr"), ("mp_decimal256", "mpfr256")):
                        if field in plus and field in minus:
                            a, b = Decimal(plus[field]), Decimal(minus[field])
                            item[label] = [float((a - b) / (2 * step)), float((a + b) / step**2)]
            series.append(item)
        slopes[case] = series
    result["differences"] = slopes
    return result


def render(root, out, verification):
    m, index = inventory(root)
    check = read(verification)
    require(check["index_sha256"] == digest(root / "index.json"), "second comparator receipt")
    out.mkdir(exist_ok=False, parents=True)
    branches = {}
    rows = []
    effects = []
    groups = defaultdict(list)
    for c in m["cases"]:
        for label, b in inputs(c):
            f = root / label / "record.json"
            require(digest(f) == index["branches"][label]["sha256"], label)
            r = read(f)
            if r["status"] == "BLOCKED":
                rows.append(dict(case=c["key"], branch=b["key"], status="BLOCKED"))
                continue
            branches[label] = r
            row = diagnostic(c, b, r)
            rows.append(row)
            if b["spec"] is None:
                groups[c["arm"]].append(row)
                groups["all"].append(row)
                if "family" in c:
                    groups[
                        ("512_" if c["family"].startswith("prefix") else "complete_") + c["arm"]
                    ].append(row)
            else:
                effects.append(effect_row(c, b, r))
    write_csv(out / "trajectories.csv", rows)
    write_csv(out / "effects.csv", effects)
    bases = [r for k, r in branches.items() if k.endswith("/base")]
    missing = len(rows) - len(branches)
    closed = dict(
        split=m["split"],
        inventory_sha256=m.get("inventory_sha256"),
        replication=m.get("replication", False),
        second_comparator=check,
        source=m["commit"],
        anchor=m["freeze"],
        seed=m["seed"],
        created=m["created_utc"],
        finished=index["finished_utc"],
        exclusions=m["exclusions"],
        cases=len(m["cases"]),
        required=len(rows),
        missing=missing,
        statuses=dict(Counter(r["status"] for r in rows)),
        host=dict(
            affinity=m["host"]["affinity"],
            configured=m["host"]["threads"]["configured"],
            process_task_samples=sorted({z for r in branches.values() for z in r["tasks"]}),
            executed=m["host"]["threads"]["executed"],
            load_1m=triple([r["load"][0] for r in branches.values()]) if branches else None,
            process_peak_kib=index.get("process_peak_kib"),
        ),
    )
    if not missing:
        closed.update(
            gate_counts={
                k: dict(
                    Counter(
                        "PASS" if row["gates"][k] else "FAIL"
                        for row in branches.values()
                        if k in row["gates"]
                    )
                )
                for k in sorted({k for row in branches.values() for k in row["gates"]})
            },
            controls=dict(
                Counter(k for row in branches.values() for k, v in row["controls"].items() if v)
            ),
            mass_max={
                k: max(r["row_errors"][k] for r in branches.values() if k in r["row_errors"])
                for k in ("strict", "phase64", "fp64", "r2", "mpfr")
            },
            base_ranks={
                k: dict(
                    changed_slots=sum(x["ranks"][k]["changed_slots"] for x in bases),
                    unresolved=sum(x["ranks"][k]["unresolved_rows"] for x in bases),
                    changes=[
                        dict(key=r["key"], **c) for r in bases for c in r["ranks"][k]["changes"]
                    ],
                )
                for k in ("strict", "phase64", "fp64")
            },
            states=states(branches),
            groups=by_group(groups),
            paired=paired(groups["all"]),
            mechanisms=mechanism(bases),
            strata=strata(bases),
            responses=responses(effects, m["identity"]["controls"]["deadband"]),
        )
    (out / "summary.json").write_text(json.dumps(closed, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("verification", type=Path)
    args = p.parse_args()
    render(args.root, args.out, args.verification)
