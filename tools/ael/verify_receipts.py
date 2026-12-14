#!/usr/bin/env python3
"""Verify compact scientific evidence receipts and cross-check .ael/ receipt references.

Zero dependency on the optional AEL CLI binary.
Distinguishes byte resolution (`verified_in_checkout`) from attested local-only,
unavailable, or not-executed evidence, and catches ghost/dangling receipt IDs in .ael/.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

VALID_STATES = {
    "verified_in_checkout",
    "attested_local_only",
    "unavailable_in_public_repo",
    "not_executed",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_ael_receipt_refs(ael_dir: Path) -> list[tuple[str, str]]:
    """Find all protocol_receipt_id and evidence_receipts string literals in .ael/**/*.k."""
    refs = []
    for kfile in sorted(ael_dir.rglob("*.k")):
        if ".gen" in kfile.parts or "ext" in kfile.parts:
            continue
        text = kfile.read_text()
        rel = str(kfile.relative_to(ael_dir.parent))
        for m in re.finditer(r'protocol_receipt_id\s*=\s*"([^"]+)"', text):
            refs.append((rel, m.group(1)))
        for m in re.finditer(r'evidence_receipts\s*=\s*\[([^\]]*)\]', text, re.DOTALL):
            for sm in re.finditer(r'"([^"]+)"', m.group(1)):
                refs.append((rel, sm.group(1)))
    return refs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    receipts_path = root / "docs/evidence/receipts.json"
    data = json.loads(receipts_path.read_text())
    receipts = data.get("receipts", [])
    by_id = {}
    errors = []
    summary = []

    for r in receipts:
        rid = r.get("receipt_id", "")
        if not rid or rid in by_id:
            errors.append(f"duplicate or empty receipt_id: {rid!r}")
            continue
        by_id[rid] = r
        state = r.get("resolution_state")
        if state not in VALID_STATES:
            errors.append(f"{rid}: invalid resolution_state {state!r}")
            continue
        entity = r.get("entity") or {}
        loc = entity.get("location", "")
        expected_sha = entity.get("content_sha256")
        status = state

        if state == "verified_in_checkout":
            target = root / loc
            if not target.is_file():
                errors.append(f"{rid}: verified_in_checkout artifact missing: {loc}")
                status = "MISSING"
            elif not expected_sha:
                errors.append(f"{rid}: verified_in_checkout requires content_sha256")
                status = "NO_HASH"
            else:
                actual_sha = sha256_file(target)
                if actual_sha != expected_sha:
                    errors.append(
                        f"{rid}: SHA-256 mismatch for {loc}: expected {expected_sha}, got {actual_sha}"
                    )
                    status = "HASH_MISMATCH"
            # Check optional companion fixture hash if present
            comp_loc = entity.get("companion_fixtures")
            comp_sha = entity.get("companion_fixtures_sha256")
            if comp_loc and comp_sha:
                comp_path = root / comp_loc
                if not comp_path.is_file() or sha256_file(comp_path) != comp_sha:
                    errors.append(f"{rid}: companion fixture mismatch: {comp_loc}")
                    status = "COMPANION_MISMATCH"
        elif expected_sha and loc and not loc.startswith("private_workstation_archive:"):
            # Even for attested/not_executed/unavailable receipts that point at a tracked doc,
            # verify the referenced tracked doc hash if supplied.
            target = root / loc
            if not target.is_file() or sha256_file(target) != expected_sha:
                errors.append(f"{rid}: referenced tracked doc hash mismatch: {loc}")
                status = "DOC_HASH_MISMATCH"

        summary.append(
            {
                "receipt_id": rid,
                "resolution_state": state,
                "check_status": status,
                "location": loc,
            }
        )

    # Cross-check all .ael/*.k receipt references (catches ghost:// or unknown IDs!)
    ael_refs = extract_ael_receipt_refs(root / ".ael")
    missing_refs = []
    for rel, rid in ael_refs:
        if rid not in by_id:
            msg = f"{rel}: references unknown or unresolvable receipt_id {rid!r}"
            errors.append(msg)
            missing_refs.append({"file": rel, "receipt_id": rid})

    # Also cross-check control_matrix.json receipt_ids
    cm_path = root / "docs/evidence/control_matrix.json"
    if cm_path.is_file():
        cm = json.loads(cm_path.read_text())
        for ctrl in cm.get("controls", []):
            for rid in ctrl.get("receipt_ids", []):
                if rid not in by_id:
                    errors.append(f"control_matrix.json ({ctrl.get('control_id')}): unknown receipt_id {rid!r}")

    report = {
        "ok": len(errors) == 0,
        "receipt_count": len(receipts),
        "ael_receipt_references_checked": len(ael_refs),
        "verified_in_checkout": sum(1 for s in summary if s["resolution_state"] == "verified_in_checkout"),
        "attested_local_only": sum(1 for s in summary if s["resolution_state"] == "attested_local_only"),
        "unavailable_in_public_repo": sum(1 for s in summary if s["resolution_state"] == "unavailable_in_public_repo"),
        "not_executed": sum(1 for s in summary if s["resolution_state"] == "not_executed"),
        "errors": errors,
        "receipts": summary,
    }

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"receipts: {report['receipt_count']} total "
            f"({report['verified_in_checkout']} verified_in_checkout, "
            f"{report['attested_local_only']} attested_local_only, "
            f"{report['unavailable_in_public_repo']} unavailable_in_public_repo, "
            f"{report['not_executed']} not_executed) | "
            f".ael refs checked: {report['ael_receipt_references_checked']} | "
            f"errors: {len(errors)}"
        )
        for e in errors:
            print(f"  ERROR: {e}", file=sys.stderr)

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
