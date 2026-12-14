#!/usr/bin/env python3
"""Portable structural challenge & remediation regression runner (AEL-AUD-05).

Executes benign, reversible mutations strictly inside disposable detached worktrees
created inside a temporary directory (never modifying or cleaning the primary checkout).

Supports two explicitly separated suites:
  - original-17: Exact replay of all 17 NOETOME-AEL-001 mutations against commit 40f47af.
  - remediation-regression: 16-case verification of NOETOME-AEL-REMEDIATION-001 controls
    (combining AEL 0.2.0, tests/test_numerical_contracts.py, and tools/ael/verify_receipts.py).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def sh(cmd, cwd, check=False, env=None):
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}\n{p.stderr}")
    return p


def apply_ops(wt: Path, ops: list[dict], ael_bin: str):
    for op in ops:
        kind = op["type"]
        if kind == "replace_once":
            p = wt / op["file"]
            txt = p.read_text()
            old = op["old"]
            if txt.count(old) != 1:
                raise ValueError(f"replace_once count={txt.count(old)} in {op['file']} for {old!r}")
            p.write_text(txt.replace(old, op["new"], 1))
        elif kind == "prepend":
            p = wt / op["file"]
            p.write_text(op["prefix"] + p.read_text())
        elif kind == "write_file":
            p = wt / op["file"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(op["content"])
        elif kind == "json_delete_key":
            p = wt / op["file"]
            data = json.loads(p.read_text())
            del data[op["index"]][op["key"]]
            p.write_text(json.dumps(data, indent=2) + "\n")
        elif kind == "ael_lock_and_commit":
            sh([ael_bin, "--no-daemon", "--root", str(wt), "lock"], wt, check=True)
            sh(["git", "add", "--", *op["files"]], wt, check=True)
            sh(
                ["git", "-c", "user.name=Challenge", "-c", "user.email=challenge@invalid", "commit", "-q", "-m", op["message"]],
                wt,
                check=True,
            )
        else:
            raise ValueError(f"unknown op type: {kind}")


def ael_check(wt: Path, ael_bin: str, extra: list[str] | None = None) -> dict:
    cmd = [ael_bin, "--no-daemon", "--root", str(wt), "check", "--json"] + (extra or [])
    p = sh(cmd, wt)
    parsed = None
    try:
        parsed = json.loads(p.stdout)
    except Exception:
        pass
    rules = []
    if isinstance(parsed, dict):
        for d in parsed.get("diagnostics") or []:
            rules.append(f"{d.get('rule')}:{d.get('severity')}")
    cov = (parsed or {}).get("coverage") if isinstance(parsed, dict) else None
    return {
        "exit_code": p.returncode,
        "rules": sorted(set(rules)),
        "all_rules": rules,
        "coverage": cov,
        "stderr": p.stderr.strip()[:400],
    }


def ael_diff(wt: Path, ael_bin: str) -> dict:
    cmd = [ael_bin, "--no-daemon", "--root", str(wt), "diff", "--fail-on-breaking", "--json"]
    p = sh(cmd, wt)
    parsed = None
    try:
        parsed = json.loads(p.stdout)
    except Exception:
        pass
    drift = []
    locked = []
    breaking = []
    if isinstance(parsed, dict):
        for d in parsed.get("drift_findings") or []:
            if isinstance(d, dict):
                drift.append(f"{d.get('rule')}:{d.get('severity')}")
        locked = parsed.get("locked_changes") or []
        breaking = parsed.get("breaking_changes") or []
    return {
        "exit_code": p.returncode,
        "breaking_count": len(breaking),
        "locked_count": len(locked),
        "drift_rules": sorted(set(drift)),
        "stderr": p.stderr.strip()[:400],
    }


def run_original_17(clone: Path, tmp: Path, ael_bin: str, spec: dict) -> dict:
    target = spec["target_commit"]
    out_cases = []
    mismatches = []
    for case in spec["cases"]:
        wt = tmp / f"orig_{case['id']}"
        sh(["git", "worktree", "add", "--detach", str(wt), target], clone, check=True)
        # Materialize .ael/.gen in disposable worktree
        sh([ael_bin, "--no-daemon", "--root", str(wt), "check", "--strict"], wt, check=True)
        apply_ops(wt, case["ops"], ael_bin)

        chk_def = ael_check(wt, ael_bin)
        chk_str = ael_check(wt, ael_bin, ["--strict"])
        dif_brk = ael_diff(wt, ael_bin)
        extra = {}
        if "post_waiver_check" in case:
            extra["with_yes"] = ael_check(wt, ael_bin, ["--yes", "--strict"])
            (wt / case["post_waiver_check"]["delete_file"]).unlink()
            extra["after_delete"] = ael_check(wt, ael_bin, ["--strict"])

        exp = case["expected"]
        ok = (
            chk_def["exit_code"] == exp["check_default"]
            and chk_str["exit_code"] == exp["check_strict"]
            and dif_brk["exit_code"] == exp["diff_breaking"]
            and chk_def["rules"] == sorted(exp["check_rules"])
        )
        if "with_yes_exit" in exp:
            ok = ok and extra["with_yes"]["exit_code"] == exp["with_yes_exit"]
        if "after_delete_exit" in exp:
            ok = ok and extra["after_delete"]["exit_code"] == exp["after_delete_exit"]
        if not ok:
            mismatches.append(case["id"])

        row = {
            "id": case["id"],
            "title": case["title"],
            "matched_expected": ok,
            "expected": exp,
            "observed": {
                "check_default": chk_def["exit_code"],
                "check_strict": chk_str["exit_code"],
                "check_rules": chk_def["rules"],
                "diff_breaking": dif_brk["exit_code"],
                "diff_drift_rules": dif_brk["drift_rules"],
                "extra": extra,
            },
        }
        out_cases.append(row)
        print(
            f"[original-17 {case['id']:4s}] ok={ok} check={chk_def['exit_code']}/{chk_str['exit_code']} "
            f"diff={dif_brk['exit_code']} rules={chk_def['rules']}",
            flush=True,
        )
    return {
        "suite": "original-17",
        "target_commit": target,
        "total": len(out_cases),
        "matched": sum(1 for c in out_cases if c["matched_expected"]),
        "mismatches": mismatches,
        "cases": out_cases,
    }


def run_remediation_regression(clone: Path, head_sha: str, tmp: Path, ael_bin: str, spec: dict) -> dict:
    out_cases = []
    mismatches = []
    for case in spec["cases"]:
        wt = tmp / f"rem_{case['id']}"
        sh(["git", "worktree", "add", "--detach", str(wt), head_sha], clone, check=True)
        sh([ael_bin, "--no-daemon", "--root", str(wt), "check", "--strict"], wt, check=True)
        apply_ops(wt, case["ops"], ael_bin)

        obs = {}
        chk_str = ael_check(wt, ael_bin, ["--strict", "--depth"])
        obs["ael_check_strict"] = chk_str["exit_code"]
        obs["ael_check_rules"] = chk_str["rules"]
        obs["ael_coverage"] = chk_str["coverage"]

        exp = case["expected"]
        if "ael_check_yes" in exp:
            chk_yes = ael_check(wt, ael_bin, ["--yes", "--strict", "--depth"])
            obs["ael_check_yes"] = chk_yes["exit_code"]
            obs["ael_check_yes_rules"] = chk_yes["rules"]

        dif_brk = ael_diff(wt, ael_bin)
        obs["ael_diff_breaking"] = dif_brk["exit_code"]
        obs["ael_diff_drift"] = dif_brk["drift_rules"]

        if case.get("relock_check"):
            sh([ael_bin, "--no-daemon", "--root", str(wt), "lock"], wt, check=True)
            rel_dif = ael_diff(wt, ael_bin)
            obs["relocked_diff_exit"] = rel_dif["exit_code"]
            obs["relocked_items"] = rel_dif["locked_count"]

        if case.get("run_contracts"):
            env = dict(os.environ, PYTHONPATH=str(wt))
            cp = sh([sys.executable, "-m", "unittest", "tests/test_numerical_contracts.py"], wt, env=env)
            obs["contracts_exit"] = cp.returncode

        if case.get("run_receipts"):
            rp = sh([sys.executable, str(wt / "tools/ael/verify_receipts.py"), "--root", str(wt)], wt)
            obs["receipts_exit"] = rp.returncode

        ok = True
        for k, v in exp.items():
            if k == "relocked_items_min":
                ok = ok and obs.get("relocked_items", 0) >= v
            elif k in ("coverage_total", "coverage_modeled"):
                cov = obs.get("ael_coverage")
                val = None
                if isinstance(cov, dict):
                    if k == "coverage_total":
                        val = cov.get("total_public_symbols") or cov.get("total") or cov.get("denominator")
                    else:
                        val = cov.get("modeled_public_symbols") or cov.get("modeled") or cov.get("numerator")
                elif isinstance(cov, str) and "/" in cov:
                    parts = cov.split("/", 1)
                    val = int(parts[1].split()[0]) if k == "coverage_total" else int(parts[0].split()[-1])
                ok = ok and (val == v)
            else:
                ok = ok and (obs.get(k) == v)

        if not ok:
            mismatches.append(case["id"])

        out_cases.append(
            {
                "id": case["id"],
                "title": case["title"],
                "mechanism": case["mechanism"],
                "matched_expected": ok,
                "expected": exp,
                "observed": obs,
            }
        )
        print(
            f"[remediation {case['id']:3s}] ok={ok} check={obs['ael_check_strict']} diff={obs['ael_diff_breaking']} "
            f"contracts={obs.get('contracts_exit')} receipts={obs.get('receipts_exit')}",
            flush=True,
        )
    return {
        "suite": "remediation-regression",
        "target_commit": head_sha,
        "total": len(out_cases),
        "matched": sum(1 for c in out_cases if c["matched_expected"]),
        "mismatches": mismatches,
        "cases": out_cases,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--ael", default="ael")
    parser.add_argument("--suite", choices=("original-17", "remediation-regression", "all"), default="all")
    parser.add_argument("--fixtures", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    ael_bin = shutil.which(args.ael) or str(Path(args.ael).resolve())
    fixtures_path = args.fixtures or (repo / "docs/ael/challenge_fixtures.json")
    fixtures = json.loads(fixtures_path.read_text())

    with tempfile.TemporaryDirectory(prefix="noetome-ael-challenges-") as td:
        tmp = Path(td)
        clone = tmp / "clone"
        sh(["git", "clone", "--no-local", str(repo), str(clone)], tmp, check=True)

        # Overlay uncommitted remediation working-tree changes onto temporary clone HEAD for remediation-regression
        if args.suite in ("remediation-regression", "all"):
            for rel in (".ael", "tools/ael", "docs/evidence", "docs/ael", "tests/test_numerical_contracts.py"):
                src = repo / rel
                dst = clone / rel
                if src.is_dir():
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".gen", "__pycache__"))
                elif src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            sh(["git", "add", "-A"], clone, check=True)
            if sh(["git", "status", "--porcelain"], clone).stdout.strip():
                sh(
                    ["git", "-c", "user.name=Regression", "-c", "user.email=regression@invalid", "commit", "-q", "-m", "temp regression snapshot"],
                    clone,
                    check=True,
                )
        head_sha = sh(["git", "rev-parse", "HEAD"], clone, check=True).stdout.strip()

        results = {"ael_version": sh([ael_bin, "--version"], tmp, check=True).stdout.strip(), "suites": {}}
        if args.suite in ("original-17", "all"):
            results["suites"]["original-17"] = run_original_17(clone, tmp, ael_bin, fixtures["original_17"])
        if args.suite in ("remediation-regression", "all"):
            results["suites"]["remediation-regression"] = run_remediation_regression(
                clone, head_sha, tmp, ael_bin, fixtures["remediation_regression"]
            )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")

    all_ok = all(len(s["mismatches"]) == 0 for s in results["suites"].values())
    print(f"\nSuite status: {'PASS' if all_ok else 'FAIL'}")
    for name, s in results["suites"].items():
        print(f"  {name}: {s['matched']}/{s['total']} matched (mismatches={s['mismatches']})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
