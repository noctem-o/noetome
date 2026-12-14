#!/usr/bin/env python3
"""Exercise tools/ael/ci_report.py across all 6 workflow cases from NOETOME-AEL-AUDIT-001.

Runs strictly inside a disposable temporary clone/worktree and never mutates the primary checkout.
Cases:
  1. initial_adoption: base without .ael/
  2. structural_failure_with_usable_diff: bound C symbol renamed (check fails, diff still runs)
  3. breaking_architectural_change: loosened Bound in .ael/system.k
  4. lock_update_requiring_review: weakened verifier + ael lock
  5. operational_diff_failure: nonexistent comparison base + diff CLI exit-2 shim
  6. manual_dispatch: workflow_dispatch without comparison base
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def sh(cmd, cwd, check=True, env=None):
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"cmd failed ({p.returncode}): {cmd}\n{p.stderr}")
    return p


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--ael", default="ael")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    ael_bin = shutil.which(args.ael) or str(Path(args.ael).resolve())
    ci_script = repo / "tools/ael/ci_report.py"

    with tempfile.TemporaryDirectory(prefix="noetome-ci-cases-") as td:
        tmp = Path(td)
        clone = tmp / "repo"
        sh(["git", "clone", "--no-local", str(repo), str(clone)], tmp)

        # Ensure current working tree files (including remediated .ael/ and tools/ael/) are committed
        # onto a disposable branch in the temporary clone so all 6 cases exercise exact current code.
        for rel in (".ael", "tools/ael", "docs/evidence", "tests/test_numerical_contracts.py"):
            src = repo / rel
            dst = clone / rel
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".gen", "__pycache__"))
            elif src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        sh(["git", "add", "-A"], clone)
        if sh(["git", "status", "--porcelain"], clone).stdout.strip():
            sh(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@invalid", "commit", "-m", "temp head"],
                clone,
            )
        head_sha = sh(["git", "rev-parse", "HEAD"], clone).stdout.strip()
        no_ael_base = "d32e71eb7c89fc22ecd64aa914171a57b49fa29d"

        def make_wt(name: str) -> Path:
            wt = tmp / name
            sh(["git", "worktree", "add", "--detach", str(wt), head_sha], clone)
            return wt

        def run_ci(wt: Path, name: str, mode: str, base: str | None, ael_override: str | None = None, accept_spec: bool = True):
            out_json = tmp / f"{name}.json"
            out_md = tmp / f"{name}.md"
            cmd = [
                sys.executable,
                str(ci_script),
                "--root",
                str(wt),
                "--ael",
                ael_override or ael_bin,
                "--mode",
                mode,
                "--out-json",
                str(out_json),
                "--summary",
                str(out_md),
            ]
            if base is not None:
                cmd.extend(["--base", base])
            if accept_spec:
                cmd.append("--accept-spec-changes")
            p = sh(cmd, wt, check=False)
            data = json.loads(out_json.read_text())
            data["runner_exit_code"] = p.returncode
            data["summary_markdown_len"] = len(out_md.read_text())
            data["summary_preview"] = out_md.read_text()[:1200]
            return data

        def commit_all(wt: Path, msg: str):
            sh(["git", "add", "-A"], wt)
            sh(["git", "-c", "user.name=Test", "-c", "user.email=test@invalid", "commit", "-m", msg], wt)

        results = {}

        # Case 1: Initial adoption (base has no .ael/)
        wt1 = make_wt("case1_initial")
        results["case1_initial_adoption"] = run_ci(wt1, "case1", "pull_request", no_ael_base)

        # Case 2: Structural failure with usable architectural comparison
        wt2 = make_wt("case2_struct_fail")
        for f in ("src/core.h", "src/core.c"):
            p = wt2 / f
            p.write_text(p.read_text().replace("void nt_phase(", "void nt_phase_renamed("))
        commit_all(wt2, "rename nt_phase")
        results["case2_structural_failure_with_diff"] = run_ci(wt2, "case2", "pull_request", head_sha)

        # Case 3: Breaking architectural change (loosened Bound)
        wt3 = make_wt("case3_breaking")
        p = wt3 / ".ael/system.k"
        p.write_text(p.read_text().replace("limit = 0.00005", "limit = 0.00050", 1))
        commit_all(wt3, "loosen bound")
        results["case3_breaking_change"] = run_ci(wt3, "case3", "pull_request", head_sha)

        # Case 4: Lock update requiring review (weakened verifier + ael lock)
        wt4 = make_wt("case4_relock")
        p = wt4 / "tests/test_contract.py"
        p.write_text(
            p.read_text().replace(
                "    def test_outside_cone(self):\n",
                "    def test_outside_cone(self):\n        return  # weakened in fixture\n",
                1,
            )
        )
        sh([ael_bin, "--no-daemon", "--root", str(wt4), "lock"], wt4)
        commit_all(wt4, "weaken verifier and relock")
        results["case4_lock_update_review"] = run_ci(wt4, "case4", "pull_request", head_sha)

        # Case 5a: Unavailable comparison base (must NOT fall back to HEAD)
        wt5a = make_wt("case5a_missing_base")
        results["case5a_unavailable_base"] = run_ci(wt5a, "case5a", "pull_request", "nonexistent-base-rev-000")

        # Case 5b: Operational diff CLI failure (shim returning exit 2 on `diff`)
        wt5b = make_wt("case5b_diff_err")
        shim = tmp / "ael-diff-fail"
        shim.write_text(
            f"#!/bin/bash\n"
            f'for arg in "$@"; do\n'
            f'  if [ "$arg" = "diff" ]; then\n'
            f'    echo "simulated operational diff failure: base snapshot unreadable" >&2\n'
            f'    exit 2\n'
            f'  fi\n'
            f'done\n'
            f'exec "{ael_bin}" "$@"\n'
        )
        shim.chmod(0o755)
        results["case5b_operational_diff_error"] = run_ci(
            wt5b, "case5b", "pull_request", head_sha, ael_override=str(shim)
        )

        # Case 6: Manual dispatch (no comparison base)
        wt6 = make_wt("case6_manual")
        results["case6_manual_dispatch"] = run_ci(wt6, "case6", "manual_dispatch", None, accept_spec=False)

    # Assert every single one of the 6+1 cases produced its distinct expected classification!
    assertions = {
        "case1_initial_adoption": ("INITIAL_ADOPTION_CLEAN", "structural_success", "initial_adoption", 0),
        "case2_structural_failure_with_diff": ("ATTENTION_STRUCTURAL_FAILURE", "structural_failure", "clean_comparison", 1),
        "case3_breaking_change": ("ATTENTION_BREAKING_CHANGE", "structural_success", "breaking_architectural_change", 1),
        "case4_lock_update_review": ("REVIEW_REQUIRED", "structural_success", "review_required_lock_update", 0),
        "case5a_unavailable_base": ("ATTENTION_OPERATIONAL_ERROR", "structural_success", "unavailable_comparison_base", 1),
        "case5b_operational_diff_error": ("ATTENTION_OPERATIONAL_ERROR", "structural_success", "operational_diff_failure", 1),
        "case6_manual_dispatch": ("MANUAL_DISPATCH_CLEAN", "structural_success", "manual_dispatch_no_base", 0),
    }

    for k, (exp_overall, exp_chk, exp_dif, exp_rc) in assertions.items():
        r = results[k]
        got = (
            r["overall_internal_status"],
            r["structural_check"]["classification"],
            r["architectural_diff"]["classification"],
            r["runner_exit_code"],
        )
        print(f"[{k}] overall={got[0]} check={got[1]} diff={got[2]} rc={got[3]} summary_bytes={r['summary_markdown_len']}")
        assert got == (exp_overall, exp_chk, exp_dif, exp_rc), f"{k}: expected {(exp_overall, exp_chk, exp_dif, exp_rc)}, got {got}"

    # Verify Case 4 explicitly lists relocked verifier targets
    assert len(results["case4_lock_update_review"]["architectural_diff"]["locked_changes"]) >= 2
    # Verify Case 2 still populated drift_findings despite structural check failing
    assert len(results["case2_structural_failure_with_diff"]["architectural_diff"]["drift_findings"]) >= 1
    # Verify Case 5b captured stderr
    assert "simulated operational diff failure" in results["case5b_operational_diff_error"]["architectural_diff"]["stderr"]

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    print("\nALL 7 CI WORKFLOW CASES PASSED WITH DISTINCT CLASSIFICATIONS AND SUMMARIES.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
