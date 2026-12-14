#!/usr/bin/env python3
"""Recalculate and audit NOETOME-AEL-001 exploratory pilot benchmark metrics.

Reproduces all paired descriptive metrics directly from the shareable compact
evidence packet (docs/ael/benchmark_pilot_evidence.json), reconciles tool-call
and token accounting (including send_message=1 per subagent), separates direct
file-read calls from unique directly read files and indirect AEL command
output, and optionally cross-checks historical docs/ael-001-results.json.

No AEL dependency required.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METRICS = (
    "wall_seconds",
    "planner_turns",
    "tool_calls_total",
    "file_read_calls",
    "unique_file_count",
    "tool_output_chars",
    "peak_context_tokens",
    "sum_new_input_tokens",
    "sum_cache_read_tokens",
    "sum_total_input_tokens",
    "sum_output_tokens",
)


def audit_pilot(evidence_path: Path, historical_path: Path | None = None) -> tuple[dict, list[str]]:
    packet = json.loads(evidence_path.read_text(encoding="utf-8"))
    by_key = {cell["key"]: cell for cell in packet["cells"]}
    errors: list[str] = []

    hist_by_key = {}
    if historical_path and historical_path.exists():
        hist = json.loads(historical_path.read_text(encoding="utf-8"))
        hist_by_key = {row["key"]: row for row in hist.get("agent_benchmark_2x2", [])}

    accounting = {}
    for key in ("A_large", "B_large", "A_small", "B_small"):
        c = by_key[key]
        input_sum = c["sum_new_input_tokens"] + c["sum_cache_read_tokens"]
        if input_sum != c["sum_total_input_tokens"]:
            errors.append(f"{key}: sum_new + sum_cache != sum_total_input_tokens")

        unique_len = len(set(c["unique_files_read"]))
        if unique_len != c["unique_file_count"]:
            errors.append(f"{key}: len(set(unique_files_read)) != unique_file_count")

        tool_breakdown_sum = (
            c["file_read_calls"]
            + c["ael_command_calls"]
            + c["other_command_calls"]
            + c["send_message_calls"]
            + sum(c.get("other_tool_calls", {}).values())
        )
        unaccounted = c["tool_calls_total"] - tool_breakdown_sum
        if unaccounted != 0:
            errors.append(f"{key}: unaccounted tool calls = {unaccounted}")

        hist_disagreements = []
        if key in hist_by_key:
            for k in METRICS + ("ael_command_calls", "other_command_calls"):
                if k in hist_by_key[key] and hist_by_key[key][k] != c.get(k):
                    hist_disagreements.append(k)
            if hist_disagreements:
                errors.append(f"{key}: historical numeric mismatch on {hist_disagreements}")

        accounting[key] = {
            "model_config_label": c["model_config_label"],
            "is_local_model": c["is_local_model"],
            "input_sum_matches_total": input_sum == c["sum_total_input_tokens"],
            "unique_file_list_entries": unique_len,
            "file_read_calls": c["file_read_calls"],
            "ael_command_calls": c["ael_command_calls"],
            "other_command_calls": c["other_command_calls"],
            "send_message_calls": c["send_message_calls"],
            "unaccounted_tool_calls": unaccounted,
            "historical_commit_disagreements": hist_disagreements,
        }

    pairs = {}
    for tier in ("large", "small"):
        ctrl = by_key[f"A_{tier}"]
        trt = by_key[f"B_{tier}"]
        pairs[tier] = {}
        for m in METRICS:
            pct = round(100.0 * (ctrl[m] - trt[m]) / ctrl[m], 4) if ctrl[m] else None
            pairs[tier][m] = {
                "control": ctrl[m],
                "ael_treatment_bundle": trt[m],
                "percent_reduction": pct,
            }

    result = {
        "study_id": packet["study_id"],
        "epistemic_classification": packet["epistemic_classification"],
        "ael_adoption_recommendation": packet["ael_adoption_recommendation"],
        "non_causal_warning": (
            "Descriptive pilot metrics only (n=1/cell, confounded treatment bundle, "
            "no independent blinded scoring, no local models tested)."
        ),
        "accounting": accounting,
        "pairs": pairs,
        "errors": errors,
    }
    return result, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path("docs/ael/benchmark_pilot_evidence.json"),
    )
    parser.add_argument(
        "--historical",
        type=Path,
        default=Path("docs/ael-001-results.json"),
    )
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    args = parser.parse_args(argv)

    result, errors = audit_pilot(args.evidence, args.historical)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
