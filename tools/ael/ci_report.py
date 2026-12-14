#!/usr/bin/env python3
"""Informational AEL CI runner & review reporter (AEL-AUD-04).

Separates structural checking, architectural comparison, and evidence-receipt checks;
preserves every exit code and stderr diagnostic; handles initial adoption, breaking
changes, lock/review updates, operational diff failures, and manual dispatch without
ever silently falling back to HEAD or masking failures behind a green banner.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path) -> dict:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    return {
        "command": cmd,
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def git_rev_exists(cwd: Path, rev: str) -> bool:
    p = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"], cwd=cwd, capture_output=True)
    return p.returncode == 0


def git_file_exists_at(cwd: Path, rev: str, path: str) -> bool:
    p = subprocess.run(["git", "cat-file", "-e", f"{rev}:{path}"], cwd=cwd, capture_output=True)
    return p.returncode == 0


def evaluate_ci(
    root: Path,
    ael_bin: str,
    mode: str,
    base_rev: str | None,
    head_rev: str,
    accept_spec_changes: bool,
    run_receipts: bool,
) -> dict:
    # 1. Structural check (in-process via --no-daemon; NOTE: --no-daemon is NOT network isolation)
    check_cmd = [ael_bin, "--no-daemon", "--root", str(root), "check", "--strict", "--depth", "--json"]
    if accept_spec_changes:
        check_cmd.append("--yes")
    if mode == "pull_request" and base_rev and git_rev_exists(root, base_rev):
        check_cmd.extend(["--base", base_rev])
    check_raw = run_cmd(check_cmd, root)
    check_json = None
    try:
        check_json = json.loads(check_raw["stdout"])
    except Exception:
        check_json = None

    if check_raw["exit_code"] == 0 and check_json is not None:
        check_class = "structural_success"
    elif check_json is not None:
        check_class = "structural_failure"
    else:
        check_class = "structural_operational_error"

    check_diags = (check_json or {}).get("diagnostics") or []
    check_summary = {
        "classification": check_class,
        "exit_code": check_raw["exit_code"],
        "entities": (check_json or {}).get("entities"),
        "coverage": (check_json or {}).get("coverage"),
        "coverage_label": (check_json or {}).get("coverage_label"),
        "diagnostic_count": len(check_diags),
        "diagnostics": [
            {
                "rule": d.get("rule"),
                "severity": d.get("severity"),
                "message": d.get("message"),
                "location": d.get("location"),
            }
            for d in check_diags[:25]
        ],
        "stderr": check_raw["stderr"].strip()[:2000],
    }

    # 2. Architectural comparison (runs unconditionally even if structural check failed!)
    diff_summary: dict = {
        "classification": None,
        "exit_code": None,
        "base": base_rev,
        "head": head_rev,
        "breaking_changes": [],
        "locked_changes": [],
        "contract_text_changes": [],
        "drift_findings": [],
        "initial_adoption_inventory": None,
        "stderr": "",
    }

    if mode == "manual_dispatch" or not base_rev:
        diff_summary["classification"] = "manual_dispatch_no_base"
        diff_summary["exit_code"] = None
    elif not git_rev_exists(root, base_rev):
        # NEVER silently fall back to HEAD!
        diff_summary["classification"] = "unavailable_comparison_base"
        diff_summary["exit_code"] = 2
        diff_summary["stderr"] = f"Comparison base revision `{base_rev}` cannot be resolved in local Git history (no fallback to HEAD)."
    elif not git_file_exists_at(root, base_rev, ".ael/kcl.mod"):
        # Initial adoption: base has no .ael/. Do NOT misclassify newly added ignore globs as regressions.
        diff_summary["classification"] = "initial_adoption"
        diff_summary["exit_code"] = 0
        map_raw = run_cmd([ael_bin, "--no-daemon", "--root", str(root), "map", "--json"], root)
        map_json = None
        try:
            map_json = json.loads(map_raw["stdout"])
        except Exception:
            map_json = None
        kcl_mod = (root / ".ael/kcl.mod").read_text() if (root / ".ael/kcl.mod").is_file() else ""
        diff_summary["initial_adoption_inventory"] = {
            "total_entities": (map_json or {}).get("total_entities"),
            "component_count": len((map_json or {}).get("components") or []),
            "components": [c.get("id") for c in (map_json or {}).get("components") or []],
            "kcl_mod_excerpt": kcl_mod.strip(),
            "note": "Base revision has no .ael/kcl.mod; establishing initial architectural baseline rather than diffing regressions.",
        }
    else:
        diff_cmd = [
            ael_bin,
            "--no-daemon",
            "--root",
            str(root),
            "diff",
            "--fail-on-breaking",
            "--base",
            base_rev,
            head_rev,
            "--json",
        ]
        diff_raw = run_cmd(diff_cmd, root)
        diff_summary["exit_code"] = diff_raw["exit_code"]
        diff_summary["stderr"] = diff_raw["stderr"].strip()[:2000]
        diff_json = None
        try:
            diff_json = json.loads(diff_raw["stdout"])
        except Exception:
            diff_json = None

        if diff_raw["exit_code"] not in (0, 1) or diff_json is None:
            diff_summary["classification"] = "operational_diff_failure"
        else:
            breaking = diff_json.get("breaking_changes") or []
            locked = diff_json.get("locked_changes") or []
            text_changes = diff_json.get("contract_text_changes") or []
            drift = diff_json.get("drift_findings") or []
            diff_summary["breaking_changes"] = breaking
            diff_summary["locked_changes"] = locked
            diff_summary["contract_text_changes"] = text_changes
            diff_summary["drift_findings"] = drift

            if diff_raw["exit_code"] == 1 or len(breaking) > 0:
                diff_summary["classification"] = "breaking_architectural_change"
            elif len(locked) > 0 or len(text_changes) > 0:
                diff_summary["classification"] = "review_required_lock_update"
            else:
                diff_summary["classification"] = "clean_comparison"

    # 3. Optional evidence receipts check
    receipts_summary = None
    receipt_script = root / "tools/ael/verify_receipts.py"
    if run_receipts and receipt_script.is_file():
        rcpt_raw = run_cmd([sys.executable, str(receipt_script), "--root", str(root), "--json"], root)
        rcpt_json = None
        try:
            rcpt_json = json.loads(rcpt_raw["stdout"])
        except Exception:
            rcpt_json = None
        receipts_summary = {
            "exit_code": rcpt_raw["exit_code"],
            "ok": bool((rcpt_json or {}).get("ok")),
            "receipt_count": (rcpt_json or {}).get("receipt_count"),
            "verified_in_checkout": (rcpt_json or {}).get("verified_in_checkout"),
            "attested_local_only": (rcpt_json or {}).get("attested_local_only"),
            "unavailable_in_public_repo": (rcpt_json or {}).get("unavailable_in_public_repo"),
            "not_executed": (rcpt_json or {}).get("not_executed"),
            "errors": (rcpt_json or {}).get("errors") or ([rcpt_raw["stderr"].strip()] if rcpt_raw["stderr"].strip() else []),
        }

    # 4. Compute honest overall informational classification (never conceal an internal failure!)
    issues = []
    if check_summary["classification"] != "structural_success":
        issues.append(check_summary["classification"])
    if diff_summary["classification"] in (
        "operational_diff_failure",
        "unavailable_comparison_base",
        "breaking_architectural_change",
        "review_required_lock_update",
    ):
        issues.append(diff_summary["classification"])
    if receipts_summary is not None and not receipts_summary["ok"]:
        issues.append("evidence_receipt_failure")

    if any(x in issues for x in ("structural_operational_error", "operational_diff_failure", "unavailable_comparison_base")):
        overall = "ATTENTION_OPERATIONAL_ERROR"
    elif "structural_failure" in issues or "evidence_receipt_failure" in issues:
        overall = "ATTENTION_STRUCTURAL_FAILURE"
    elif "breaking_architectural_change" in issues:
        overall = "ATTENTION_BREAKING_CHANGE"
    elif "review_required_lock_update" in issues:
        overall = "REVIEW_REQUIRED"
    elif diff_summary["classification"] == "initial_adoption":
        overall = "INITIAL_ADOPTION_CLEAN"
    elif diff_summary["classification"] == "manual_dispatch_no_base":
        overall = "MANUAL_DISPATCH_CLEAN"
    else:
        overall = "CLEAN"

    return {
        "informational_only": True,
        "overall_internal_status": overall,
        "issues": issues,
        "mode": mode,
        "structural_check": check_summary,
        "architectural_diff": diff_summary,
        "evidence_receipts": receipts_summary,
    }


def render_markdown(report: dict) -> str:
    chk = report["structural_check"]
    dif = report["architectural_diff"]
    rcpt = report["evidence_receipts"]
    lines = [
        "## AEL Architecture Check (Informational — Non-Blocking)",
        "",
        f"**Overall internal status:** `{report['overall_internal_status']}`  ",
        f"**Mode:** `{report['mode']}` · **Not a mandatory merge gate; passing AEL does NOT prove numerical or scientific correctness.**",
        "",
        "| Stage | Classification | Exit Code | Key Details |",
        "|---|---|---:|---|",
        f"| Structural check (`ael --no-daemon check --strict --depth`) | `{chk['classification']}` | `{chk['exit_code']}` | entities={chk['entities']}, diagnostics={chk['diagnostic_count']}, coverage={chk['coverage']} |",
        f"| Architectural comparison (`ael diff --fail-on-breaking`) | `{dif['classification']}` | `{dif['exit_code'] if dif['exit_code'] is not None else 'N/A'}` | breaking={len(dif['breaking_changes'])}, locked_review={len(dif['locked_changes'])}, text_review={len(dif['contract_text_changes'])}, drift={len(dif['drift_findings'])} |",
    ]
    if rcpt is not None:
        lines.append(
            f"| Evidence receipts (`tools/ael/verify_receipts.py`) | `{'ok' if rcpt['ok'] else 'failed'}` | `{rcpt['exit_code']}` | total={rcpt['receipt_count']} (checkout={rcpt['verified_in_checkout']}, local={rcpt['attested_local_only']}, unavailable={rcpt['unavailable_in_public_repo']}, not_exec={rcpt['not_executed']}) |"
        )
    lines.append("")

    if chk["diagnostics"]:
        lines.append("### Structural Check Diagnostics")
        for d in chk["diagnostics"]:
            loc = d.get("location") or {}
            where = f" ({loc.get('file')}:{loc.get('line')})" if loc.get("file") else ""
            lines.append(f"- **[{d.get('severity')}] `{d.get('rule')}`**{where}: {d.get('message')}")
        lines.append("")
    if chk["stderr"]:
        lines.extend(["### Structural Check Stderr", "```text", chk["stderr"], "```", ""])

    if dif["classification"] == "initial_adoption" and dif["initial_adoption_inventory"]:
        inv = dif["initial_adoption_inventory"]
        lines.extend([
            "### Initial Architectural Adoption",
            f"- Base revision `{dif['base']}` has no `.ael/kcl.mod`; establishing initial baseline ({inv['total_entities']} entities across {inv['component_count']} components).",
            f"- Components: `{', '.join(inv['components'])}`",
            "",
        ])
    elif dif["classification"] == "manual_dispatch_no_base":
        lines.extend([
            "### Manual Dispatch (No Comparison Base)",
            "- Triggered without a PR comparison base; structural check ran against current checkout only (no synthetic `HEAD..HEAD` diff).",
            "",
        ])
    elif dif["classification"] in ("operational_diff_failure", "unavailable_comparison_base"):
        lines.extend([
            f"### Comparison Error (`{dif['classification']}`)",
            f"- Base: `{dif['base']}` → Head: `{dif['head']}` (exit `{dif['exit_code']}`)",
            "```text",
            dif["stderr"] or "(no stderr captured)",
            "```",
            "",
        ])

    if dif["breaking_changes"]:
        lines.append("### Breaking Architectural Changes (Review Required)")
        for b in dif["breaking_changes"]:
            lines.append(f"- `{json.dumps(b, sort_keys=True)}`")
        lines.append("")

    if dif["locked_changes"]:
        lines.append("### Lockfile / Verifier Changes — Review Required")
        for l in dif["locked_changes"]:
            lines.append(f"- **[{l.get('status')}]** `{l.get('target')}` ({l.get('file')}): {l.get('detail')}")
        lines.append("")

    if dif["contract_text_changes"]:
        lines.append("### Contract Text Changes — Review Required")
        for t in dif["contract_text_changes"][:20]:
            lines.append(f"- `{json.dumps(t, sort_keys=True)}`")
        lines.append("")

    if dif["drift_findings"]:
        lines.append("### Code Drift Advisories / Findings")
        for dr in dif["drift_findings"][:20]:
            lines.append(f"- **[{dr.get('severity')}] `{dr.get('rule')}`**: {dr.get('message')}")
        lines.append("")

    if rcpt is not None and rcpt["errors"]:
        lines.append("### Evidence Receipt Errors")
        for e in rcpt["errors"]:
            lines.append(f"- {e}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--ael", default="ael")
    parser.add_argument("--mode", choices=("pull_request", "manual_dispatch"), required=True)
    parser.add_argument("--base", default=None)
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--accept-spec-changes", action="store_true")
    parser.add_argument("--skip-receipts", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args(argv)

    report = evaluate_ci(
        root=args.root.resolve(),
        ael_bin=args.ael,
        mode=args.mode,
        base_rev=args.base,
        head_rev=args.head,
        accept_spec_changes=args.accept_spec_changes,
        run_receipts=not args.skip_receipts,
    )
    md = render_markdown(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(md)
    print(md)
    # Exit non-zero on internal failures or breaking/operational errors so step logs stay honest;
    # callers wishing informational behavior handle step/job continue-on-error explicitly.
    if report["overall_internal_status"] in (
        "ATTENTION_OPERATIONAL_ERROR",
        "ATTENTION_STRUCTURAL_FAILURE",
        "ATTENTION_BREAKING_CHANGE",
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
