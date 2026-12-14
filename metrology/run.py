"""Fresh, serial author runs. Preserve each attempt, including exceptions and absent branches."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.replay import Session
from metrology import edits, effects, fetch, metrics, oracle, plan, workload
from noetome.engine import PROFILES, Engine
from noetome.experiment import peak_kib
from noetome.model import CHECKPOINT, sha
from noetome.provenance import build_record, host, tasks
from noetome.trace import numerical_digest
from reference import fp64, r1


def stamp():
    return datetime.now(timezone.utc).isoformat()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def publish(path, x):
    data = encode(x)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return sha(data)


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def identity(engines):
    import sentencepiece
    import torch

    bins = {k: e.build for k, e in engines.items()}
    for key in ("oracle", "r1", "r1-trace", "suffix.so"):
        bins[key] = build_record(Path("build") / key)
    sources = {
        str(p): hash_file(p)
        for root in ("metrology", "noetome", "scripts", "experiments", "src", "reference")
        for p in sorted(Path(root).rglob("*"))
        if p.suffix in (".py", ".c", ".h", ".patch", ".mk", ".json") or p.name == "Makefile"
    }
    sources["Makefile"] = hash_file(Path("Makefile"))
    sources["scripts/cpu"] = hash_file(Path("scripts/cpu"))
    libraries = {
        Path(line.split()[-1])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if ".so" in line
        and line.split()[-1].startswith("/")
        and any(
            t in line.split()[-1]
            for t in ("blas", "libm.so", "libc.so", "sentencepiece", "_multiarray_umath")
        )
    }
    for line in subprocess.check_output(["ldd", "build/oracle"], text=True).splitlines():
        if "libmpfr" in line or "libgmp" in line:
            libraries.add(Path(line.split("=>")[1].split()[0]))
    system = host(None, None)
    fp = {}
    for k, e in engines.items():
        entry = e.run([1])[1]["entry"]
        fp[k] = dict(
            rounding=entry["rounding"],
            mxcsr_controls=entry["mxcsr"] & 0xFFC0,
            ftz=entry["ftz"],
            daz=entry["daz"],
        )
    return dict(
        build=bins,
        sources=sources,
        phases={k: sha(e.phases().tobytes()) for k, e in engines.items()},
        weights={k: e.weights_hash for k, e in engines.items()},
        libraries={p.name: hash_file(p) for p in libraries},
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        host={k: system[k] for k in ("cpu", "os", "flags_first_cpu", "libc", "libm_sha256")},
        fp=fp,
        threads=system["threads"]["configured"],
        torch_intraop=torch.get_num_threads(),
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        python_sha256=hash_file(Path(os.sys.executable)),
        sentencepiece=sentencepiece.__version__,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=os.sys.version.split()[0],
        model=json.loads(Path("reference/weights.lock.json").read_bytes()),
        data=dict(revision=fetch.REVISION, sha256=fetch.SHA),
        controls=dict(
            limits=plan.LIMITS,
            convergence=plan.CONVERGENCE,
            effect=plan.EFFECT,
            deadband=plan.DEADBAND,
            mass=plan.MASS,
        ),
    )


def engines_and_weights():
    w = fp64.weights()
    engines = {k: Engine(profile=k) for k in PROFILES}
    return engines, w


def check_weights(engines, w):
    for e in engines.values():
        if (
            e.weights.flags.writeable
            or sha(e.weights.tobytes()) != e.weights_hash
            or sha(e.model._image) != CHECKPOINT
        ):
            raise ValueError("native weight mutation")
    if any(v.flags.writeable for v in w.values()):
        raise ValueError("mutable named weights")
    return numerical_digest(w)


def base_measure(engines, w, ids):
    arrays = {}
    controls = {}
    status = {}
    parent, meta = r1.run(ids)
    plain, plain_meta = r1.run(ids, False)
    controls["r1_neutral"] = edits.bits(parent["logits"], plain["logits"])
    status["r1"] = [meta, plain_meta]
    for key, e in engines.items():
        a, info = e.run(ids, "full")
        bare, binfo = e.run(ids)
        controls[key + "_neutral"] = edits.bits(a["logits"], bare["logits"])
        controls[key + "_order"] = info["order"] == meta["order"]
        if key == "strict":
            controls["r1_identity"] = all(edits.bits(a[k], parent[k]) for k in oracle.NAMES)
            if not controls["r1_identity"]:
                from noetome.compare import first_difference

                status["first_r1_difference"] = first_difference(a, parent)
        if len(ids) > 1:
            cut = len(ids) // 2
            changed = ids[:cut] + [(t + 227) % 512 for t in ids[cut:]]
            future, _ = e.run(changed, "full")
            controls[key + "_causal"] = all(
                edits.bits(a[k][:cut], v[:cut]) for k, v in future.items()
            ) and not edits.bits(a["embedding"][cut:], future["embedding"][cut:])
            del future
        arrays[key] = a
        status[key] = [info, binfo]
    status["r1_digest"] = numerical_digest(parent)
    del parent
    arrays["r2"] = fp64.evaluate(w, ids)
    return arrays, status, controls


def edit_measure(engines, w, ids, branch, base):
    spec = branch["spec"]
    arrays = {}
    status = {}
    checks = {}
    for key, engine in engines.items():
        a, info, resolved = edits.native(engine, ids, spec, base[key])
        arrays[key] = a
        status[key] = dict(info=info, request=resolved)
        if key == "strict" and spec["site"] == edits.VALUE:
            receipt = Session(ids).audited(ids, resolved)
            checks["checked_replay"] = (
                receipt["logits"] == sha(a["logits"].tobytes()) and not receipt["continuation"]
            )
            status["replay"] = receipt
    arrays["r2"] = edits.reference(w, ids, spec)
    for k, a in arrays.items():
        if branch["key"] in ("add_zero", "unit"):
            checks[k + "_noop"] = all(edits.bits(v, base[k][name]) for name, v in a.items())
        if branch["key"] == "outside":
            p = spec["position"]
            checks[k + "_outside"] = all(
                edits.bits(v[p + 1 :], base[k][name][p + 1 :]) for name, v in a.items()
            )
            checks[k + "_inside"] = not edits.bits(a["logits"][p], base[k]["logits"][p])
    return arrays, status, checks


def part(values, rows):
    """Hash a slice at all sites, including the structural padding bytes."""
    return numerical_digest({k: a[rows] for k, a in values.items()})


def oracle_parent(raw, n, meta):
    # Keep only readouts and comparisons. Every forward pass starts from scratch.
    return dict(
        readout=meta,
        logits=(raw["mpfr/logits"], raw["low/logits"]),
        before={p: part(raw, slice(None, p)) for p in (n // 2, n - 1)},
        outside=part(raw, slice(n // 2 + 1, None)),
        full=numerical_digest(raw),
    )


def analyze(path, engines, w, case, branch, base, pair, base_mp, initial_weights):
    ids = case["tokens"]
    n = len(ids)
    ordinary = branch["spec"] is None
    before = tasks()
    if ordinary:
        arrays, status, checks = base_measure(engines, w, ids)
        pair = np.argsort(-arrays["fp64"]["logits"][-1], kind="stable")[:2].tolist()
    else:
        if base is None:
            raise ValueError("base unavailable")
        arrays, status, checks = edit_measure(engines, w, ids, branch, base)
    after = tasks()
    if check_weights(engines, w) != initial_weights:
        raise ValueError("changed reference weights")
    digests = {k: numerical_digest(v) for k, v in arrays.items()}
    row_errors = {
        k: metrics.validate(a, n, engines[k].dtype if k in PROFILES else np.float64)
        for k, a in arrays.items()
    }
    results = {}
    for k in ("strict", "phase64", "fp64"):
        results[k + "_r2"] = metrics.compare(
            arrays[k],
            arrays["r2"],
            plan.LIMITS,
            f32=k != "fp64",
            stratify=k == "strict" and ordinary,
        )
    rankings = {k: metrics.ranks(arrays[k]["logits"], arrays["r2"]["logits"]) for k in PROFILES}
    mechanisms = metrics.mechanisms(arrays["strict"], arrays["r2"], w) if ordinary else None
    mp = None
    parent = None
    raw = {}
    if branch["oracle"]:
        high, low, gaps, mp = oracle.evaluate(ids, pair, branch["spec"])
        row_errors["mpfr"] = metrics.validate(high, n, np.float64)
        for k in ("fp64", "r2"):
            results[k + "_mp"] = metrics.compare(arrays[k], high, plan.LIMITS, low=low)
        results["convergence"] = metrics.convergence(gaps, plan.CONVERGENCE)
        for k, v in (("mpfr", high), ("low", low), ("gaps", gaps)):
            raw.update({k + "/" + name: x for name, x in v.items()})
            digests[k] = numerical_digest(v)
        if ordinary and case["key"] in edits.PANEL:
            parent = oracle_parent(raw, n, mp)
        if not ordinary:
            t = branch["spec"]["position"]
            checks["mp_prefix"] = part(raw, slice(None, t)) == base_mp["before"][t]
            checks["r2_prefix"] = part(arrays["r2"], slice(None, t)) == part(
                base["r2"], slice(None, t)
            )
            if branch["key"] in ("add_zero", "unit"):
                checks["mp_noop"] = numerical_digest(raw) == base_mp["full"]
            if branch["key"] == "outside":
                checks["mp_outside"] = part(raw, slice(t + 1, None)) == base_mp["outside"]
                checks["mp_inside"] = not edits.bits(high["logits"][t], base_mp["logits"][0][t])
    logits = {k: a["logits"] for k, a in arrays.items()}
    effect = None
    if not ordinary:
        unedited = {k: a["logits"] for k, a in base.items()}
        effect = effects.estimate(unedited, logits, pair, plan.DEADBAND, base_mp["readout"], mp)
        effect["oracle_logits"] = effects.compare_logits(
            unedited, logits, base_mp["logits"], (high["logits"], low["logits"])
        )
        if branch["spec"]["operation"] == "scale":
            realized = float(np.float32(branch["spec"]["factor"]))
            if realized != branch["spec"]["factor"]:
                matched = dict(branch["spec"], factor=realized)
                r, _, _ = edits.native(engines["fp64"], ids, matched, base["fp64"])
                dose_effect = effects.measurement(
                    base["fp64"]["logits"], r["logits"], pair, plan.DEADBAND["fp64"]
                )
                effect["realized"] = dict(
                    factor=realized,
                    fp64_delta=dose_effect["delta"],
                    dose_component=dose_effect["delta"] - effect["estimates"]["fp64"]["delta"],
                    arithmetic_component=effect["estimates"]["strict"]["delta"]
                    - dose_effect["delta"],
                )
    gates = dict(
        controls=all(checks.values()),
        probability=all(v <= plan.MASS[k] for k, v in row_errors.items()),
        fp64_r2=not results["fp64_r2"]["over"],
    )
    if mp:
        for k in ("fp64_mp", "r2_mp", "convergence"):
            gates[k] = not results[k]["over"]
    if effect:
        gates["effect_r2"] = effect["contrasts"]["r2"]["absolute"] <= plan.EFFECT
        if mp:
            gates["effect_mp"] = abs(effect["mpfr"]["fp64_minus_mp"]) <= plan.EFFECT
            gates["r2_effect_mp"] = abs(effect["mpfr"]["r2_minus_mp"]) <= plan.EFFECT
            gates["effect_convergence"] = effect["mpfr"]["convergence"] <= 4 * plan.CONVERGENCE
            gates["logit_effects"] = (
                max(
                    effect["contrasts"]["r2"]["all_logits_abs"][-1],
                    effect["oracle_logits"]["fp64"]["maximum"],
                    effect["oracle_logits"]["r2"]["maximum"],
                )
                <= 2 * plan.LIMITS["logits"]
            )
    full = bool(mp) or not all(gates.values())
    for k, a in arrays.items():
        raw.update({k + "/" + s: v for s, v in a.items() if full or s == "logits"})
    # Save the common prefix once. Rehydration checks all complete tensor digests.
    # A failed comparison always gets a standalone record.
    shared = 0 if ordinary or not all(gates.values()) else branch["spec"]["position"]
    np.savez(
        path / "raw.npz", **{k: a if k.endswith("/logits") else a[shared:] for k, a in raw.items()}
    )
    record = dict(
        results=results,
        row_errors=row_errors,
        controls=checks,
        execution=status,
        gates=gates,
        digests=digests,
        ranks=rankings,
        mechanisms=mechanisms,
        oracle=mp,
        pair=pair,
        effect=effect,
        tasks=[before, after],
        raw_sha256=hash_file(path / "raw.npz"),
        full=full,
        shared_prefix=shared,
        load=os.getloadavg(),
        status="PASS" if all(gates.values()) else "FAIL",
    )
    return record, arrays, pair, parent


def code_seal():
    # Bind the prospective plan to actual Git history. Receipt is made in a
    # subsequent commit so the sealed commit never has to contain its own hash.
    path = Path("docs/001C-PROTOCOL.md")
    rev = git("log", "-1", "--format=%H", "--", str(path))
    scoped = [
        "Makefile",
        "src",
        "noetome",
        "scripts",
        "metrology",
        "experiments",
        "tests",
        "reference",
        str(path),
    ]
    if (
        len(rev) != 40
        or git(
            "diff",
            "--name-only",
            rev,
            "--",
            *scoped,
        )
        or git("ls-files", "--others", "--exclude-standard", "--", *scoped)
    ):
        raise ValueError("unfrozen protocol or source drift")
    return dict(
        commit=rev,
        tree=git("rev-parse", rev + "^{tree}"),
        utc=git("show", "-s", "--format=%cI", rev),
        protocol_sha256=hash_file(path),
    )


def seal():
    engines, _ = engines_and_weights()
    ids = identity(engines)
    if (
        ids["cpu_affinity"] != [4]
        or set(ids["threads"].values()) != {"1"}
        or ids["torch_intraop"] != 1
        or ids["cuda_visible_devices"] != ""
        or any(
            row["mxcsr_controls"] != 0x1F80 or row["rounding"] != 0 for row in ids["fp"].values()
        )
    ):
        raise ValueError("unapproved numerical profile")
    return dict(**code_seal(), identity=ids)


def manifest(split, engines, replication=False):
    ids = identity(engines)
    anchor = None
    expected = None
    if replication and split != "confirmation":
        raise ValueError("replication requires published confirmation")
    if split == "confirmation":
        anchor = code_seal()
        frozen = json.loads(Path("results/001c/seal.json").read_bytes())
        if replication:
            closed = json.loads(git("show", "HEAD:results/001c/confirmation/summary.json"))
            if (
                closed["anchor"] != anchor
                or closed["replication"]
                or frozen != dict(**anchor, identity=frozen["identity"])
            ):
                raise ValueError("replication needs the published original anchor")
            expected = closed["inventory_sha256"]
        elif frozen != dict(**anchor, identity=ids):
            raise ValueError("profile or artifact mismatch before generation")
        if (
            git("show", "HEAD:results/001c/seal.json")
            != Path("results/001c/seal.json").read_text().strip()
        ):
            raise ValueError("uncommitted seal")
    cases, counts = plan.inventory(split)
    inventory_sha256 = sha(encode(cases))
    if replication and expected != inventory_sha256:
        raise ValueError("generated inputs or branch schedule differ from the original")
    return dict(
        format="noetome.panel.v2",
        trace="noetome.run.v2 numerical arrays in private NPZ, no persisted cache",
        replication=replication,
        inventory_sha256=inventory_sha256,
        commit=git("rev-parse", "HEAD"),
        split=split,
        seed=workload.SEEDS[split],
        freeze=anchor,
        identity=ids,
        exclusions=counts,
        cases=cases,
        created_utc=stamp(),
        host=host(tasks(), tasks()),
    )


def run(root, split, replication=False):
    root.mkdir(exist_ok=False, parents=True)
    np.seterr(over="raise", invalid="raise", divide="raise", under="ignore")
    start = time.monotonic()
    engines, w = engines_and_weights()
    initial = check_weights(engines, w)
    manifest_data = manifest(split, engines, replication)
    key = publish(root / "manifest.json", manifest_data)
    cases = manifest_data["cases"]
    inventory = {
        case["key"] + "/" + b["key"]: dict(status="UNTESTED")
        for case in cases
        for b in case["branches"]
    }
    index = dict(manifest_sha256=key, branches=inventory, complete=False)
    publish(root / "index.json", index)
    print(split, stamp(), len(cases), len(inventory), key, flush=True)
    for case in cases:
        base = base_mp = pair = None
        for branch in case["branches"]:
            label = case["key"] + "/" + branch["key"]
            path = root / label
            path.mkdir(parents=True)
            print(stamp(), label, end=" ", flush=True)
            try:
                if time.monotonic() - start > 10800:
                    raise TimeoutError("panel time budget exceeded")
                if peak_kib() > 6 * 1024**2 or shutil.disk_usage(root).free < 10 * 1024**3:
                    raise MemoryError("resource stop, peak above 6 GiB or under 10 GiB free disk")
                record, arrays, readout, mp = analyze(
                    path, engines, w, case, branch, base, pair, base_mp, initial
                )
                if branch["key"] == "base":
                    base, pair, base_mp = arrays, readout, mp
                del arrays
            except Exception:
                record = dict(status="BLOCKED", error=traceback.format_exc())
            record.update(key=label, manifest_sha256=key, finished_utc=stamp())
            digest = publish(path / "record.json", record)
            inventory[label] = dict(status=record["status"], sha256=digest)
            publish(root / "index.json", index)
            print(record["status"], flush=True)
    index.update(
        complete=True,
        finished_utc=stamp(),
        elapsed=time.monotonic() - start,
        process_peak_kib=peak_kib(),
        identity_stable=identity(engines) == manifest_data["identity"],
        manifest_stable=hash_file(root / "manifest.json") == key,
    )
    publish(root / "index.json", index)
    return int(
        not (
            index["identity_stable"]
            and index["manifest_stable"]
            and all(v["status"] == "PASS" for v in inventory.values())
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=workload.SEEDS)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--replication",
        action="store_true",
        help="Reproduce published IDs on a separately recorded build/host. Ineligible for confirmation.",
    )
    args = parser.parse_args()
    raise SystemExit(run(args.root, args.split, args.replication))
