"""Exercise the recheck CLI against private copies of a pinned development archive.

No worker launches and no modifications to the source. All mutants, attempted
outcomes and receipts are retained. Never feed this directory to a study.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from . import layout

# Cut after this many original calls. None retains both executions and analysis.
# Require the targeted reason as well as the exit. A coincidental rejection fails.
TARGETS = {
    "honest-stop": (3, 3, "interrupt"),
    "missing-tangent": (2, 4, "field count"),
    "owner": (2, 4, "tensor push/e5/attention.k"),
    "order": (2, 4, "event order"),
    "truncated": (2, 4, "tensor slope"),
    "padding-sign": (2, 4, "masked sign or value"),
    "padding-peak": (2, 4, "masked sign or value"),
    "untrusted-N": (2, 4, "trace authentication"),
    "duplicate-launch": (2, 4, "duplicate launch"),
    "false-success": (2, 4, "process binding"),
    "wire-exponent": (4, 4, "dyadic bounds"),
    "inactive-edit": (5, 4, "MPFR activity"),
    "swapped-sign": (5, 4, "wrong signed displacement"),
    "early-ulp": (2, 1, "zero-or-cone/push/e5/residual.pre"),
    "bad-phase": (2, 1, "0-A/phase"),
    "summary-only": (121, 4, "missing 1-N.json"),
    "repeat-zero-sign": (122, 1, "1-A/repeat"),
    "wrong-signed-vector": (None, 4, "signed derived value"),
    "false-report": (None, 4, "analysis summary 0"),
}


def verify(path, scope, external=None):
    command = [sys.executable, "-S", "-m", "dynamics.recheck", str(path), "--scope", scope]
    if external:
        command.extend(["--expect", external])
    p = subprocess.run(command, capture_output=True, check=False)
    return p.returncode, json.loads(p.stdout), p.stderr.decode()


def save(path, data):
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def copy_prefix(src, target, limit):
    if limit is None:
        shutil.copytree(src, target, copy_function=shutil.copyfile)
        return read_json(target / "index.json")
    target.mkdir()
    (target / "branches").mkdir()
    (target / "receipts").mkdir()
    shutil.copyfile(src / "manifest.json", target / "manifest.json")
    index = read_json(src / "index.json")
    index.update(state="interrupted", reason="interrupt", analysis=None)
    for i, row in enumerate(index["rows"]):
        if i < limit:
            shutil.copytree(
                src / "branches" / row["id"],
                target / "branches" / row["id"],
                copy_function=shutil.copyfile,
            )
            name = row["id"] + ".json"
            shutil.copyfile(src / "receipts" / name, target / "receipts" / name)
        else:
            row.update(state="planned", record=None, receipt=None)
    return index


def alter_branch(case, path, index):
    row = next(row for row in reversed(index["rows"]) if row["state"] == "complete")
    if case == "honest-stop":
        return
    pidfile = path / "receipts" / (row["id"] + ".json")
    if case == "summary-only":
        pidfile.unlink()
        return
    folder = path / "branches" / row["id"]
    rec = read_json(folder / "record.json")
    ticket = read_json(pidfile)
    fields = {f["name"]: f for f in rec["fields"]}
    if case == "missing-tangent":
        rec["fields"].remove(fields["push/e5/residual.post"])
    elif case == "owner":
        fields["push/e5/attention.k"]["axes"][2] = "head"
    elif case == "order":
        rec["order"] = "0" * 64
    elif case == "duplicate-launch":
        ticket["launch"] = read_json(path / "receipts" / "0-N.json")["launch"]
    elif case == "false-success":
        ticket["code"] = 1
    elif case == "inactive-edit":
        ticket["status"]["detail"][2] = 0
        ticket["stderr"] = save(folder / "stderr", b"DYN " + layout.encode(ticket["status"]) + b"\n")
    elif case in ("untrusted-N", "swapped-sign"):
        req = bytearray((folder / "request.bin").read_bytes())
        if case == "untrusted-N":
            req[-1] ^= 1
            req[40:72] = hashlib.sha256(req[2136:]).digest()
        else:
            req[11 + 5 * 29] ^= 1
        rec["request"] = save(folder / "request.bin", req)
        if case == "untrusted-N":
            ticket["command"][-1] = rec["request"]
    else:
        data = bytearray((folder / "payload.bin").read_bytes())
        if case.startswith("padding"):
            i = fields["push/e5/attention.scores"]["offset"] + 8
            struct.pack_into("<d", data, i, -0.0 if case == "padding-sign" else 1e30)
        elif case == "truncated":
            del data[-8:]
            fields["slope"]["size"] -= 8
        elif case == "wire-exponent":
            struct.pack_into("<q", data, 12, -(2**63))
        elif case == "repeat-zero-sign":
            data[fields["push/zero/embedding"]["offset"] + 7] ^= 128
        elif case == "early-ulp":
            struct.pack_into("<d", data, fields["push/e5/residual.pre"]["offset"], math.ulp(0.0))
        elif case == "bad-phase":
            data[fields["phase"]["offset"]] ^= 1
        else:
            raise ValueError(case)
        rec["payload"] = save(folder / "payload.bin", data)
        for f in rec["fields"]:
            f["sha256"] = layout.digest(data[f["offset"] : f["offset"] + f["size"]])
    stable = layout.stable(layout.CASE, rec["spec"], rec["order"], rec["request"], rec["fields"])
    rec["stable"] = ticket["stable"] = stable
    row["record"] = save(folder / "record.json", layout.encode(rec))
    row["receipt"] = save(pidfile, layout.encode(ticket))


def alter_analysis(case, path, index):
    if case == "false-report":
        name = "0.json"
        blob = read_json(path / "analysis" / name)
        blob["loss"]["AC-e5"]["margin.last"][4] = "1@90"
        raw = layout.encode(blob)
    else:
        name = "0-inc-C160-e5-0m.bin"
        raw = bytearray((path / "analysis" / name).read_bytes())
        offset = 0
        while raw[offset : offset + 2] == b"\0\0":
            offset += 2
        n = struct.unpack_from("<h", raw, offset)[0]
        struct.pack_into("<h", raw, offset, -n)
    index["analysis"][name] = [len(raw), save(path / "analysis" / name, raw)]


def challenge(src, out, pin):
    if (
        verify(src, "inventory", pin)[0] != 0
        or read_json(src / "manifest.json")["role"] != "development"
    ):
        raise ValueError("verified development inventory required")
    out.mkdir(mode=0o700)
    save(out / "targets.json", layout.encode({"source": pin, "cases": TARGETS}))
    missed = []
    for case, (limit, want, why) in TARGETS.items():
        target = out / case
        index = copy_prefix(src, target, limit)
        if limit is None:
            alter_analysis(case, target, index)
        else:
            alter_branch(case, target, index)
        digest = save(target / "index.json", layout.encode(index))
        code, result, stderr = verify(target, "engineering")
        hit = code == result.get("exit") == want and why in json.dumps(result)
        record = {
            "case": case,
            "index": digest,
            "actual": code,
            "result": result,
            "stderr": stderr,
            "detected": hit,
        }
        save(out / (case + ".json"), layout.encode(record))
        print(case, code, "detected" if hit else result, flush=True)
        if not hit:
            missed.append(case)
    if layout.digest((src / "index.json").read_bytes()) != pin:
        raise RuntimeError("source pin moved")
    return int(bool(missed))


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("archive", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--expect", required=True)
    args = cli.parse_args()
    src = args.archive.absolute()
    out = args.destination.absolute()
    if (
        out.exists()
        or out.is_symlink()
        or out.resolve().is_relative_to(Path.cwd())
        or out.resolve().is_relative_to(src.resolve())
    ):
        cli.error("require a new directory outside the checkout and source archive")
    os.umask(0o077)
    try:
        return challenge(src, out, args.expect)
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
