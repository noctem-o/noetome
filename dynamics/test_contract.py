"""Hand-authored synthetic evidence. No runner or model imports."""

import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from dynamics import recheck

PARENT = "ca55d582c22a6c603b72562875298a06e61cd396"
SCHEMA = "noetome.dyn.v1"


def raw(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return sha256(data).hexdigest()


def save(path, obj):
    data = obj if isinstance(obj, bytes) else raw(obj)
    path.write_bytes(data)
    return sha(data)


def example(root, *, stop=False, wrong=False, pad=0.0, duplicate=2.0, corrupt=None):
    case = {"ids": [1, 2], "target": "toy", "limit": 0}
    job = {"key": "toy", "path": "fixture", "p": 53, "direction": None, "k": None, "sign": 0}
    names = ["0-toy", "1-toy"]
    manifest = {
        "schema": SCHEMA,
        "role": "fixture",
        "case": case,
        "plan": names,
        "parent": PARENT,
        "source": None,
        "build": {},
        "environment": {"cpu": 2},
    }
    manifest_id = save(root / "manifest.json", manifest)
    rows = []
    index = {
        "schema": SCHEMA,
        "attempt": "a" * 32,
        "manifest": manifest_id,
        "rows": rows,
        "state": "interrupted" if stop else "complete",
        "reason": "interrupt" if stop else None,
        "analysis": None,
    }
    (root / "receipts").mkdir()
    for i, name in enumerate(names):
        if stop and i:
            rows.append({"id": name, "state": "planned", "record": None, "receipt": None})
            break
        d = root / "branches" / name
        d.mkdir(parents=True)
        inp = save(d / "request.bin", bytes.fromhex("0100000002000000"))
        values = struct.pack(
            "<8d", 1, pad, math.nextafter(3.0, 4.0) if wrong else 3, 4, 1, 2, 1, duplicate
        )
        fields = [
            {
                "name": "attention.scores",
                "axes": ["position", "layer", "head", "key"],
                "shape": [2, 1, 1, 2],
                "dtype": "<f8",
                "offset": 0,
                "size": 32,
                "sha256": sha(values[:32]),
            },
            {
                "name": "residual.attention",
                "axes": ["position", "layer", "channel"],
                "shape": [2, 1, 1],
                "dtype": "<f8",
                "offset": 32,
                "size": 16,
                "sha256": sha(values[32:48]),
            },
            {
                "name": "ffn.rms.input",
                "axes": ["position", "layer", "channel"],
                "shape": [2, 1, 1],
                "dtype": "<f8",
                "offset": 48,
                "size": 16,
                "sha256": sha(values[48:]),
            },
        ]
        pieces = [SCHEMA.encode(), raw(case), raw(job), b"null", bytes.fromhex(inp), *map(raw, fields)]
        stable = sha(b"".join(struct.pack("<I", len(x)) + x for x in pieces))
        record = {
            "id": name,
            "manifest": manifest_id,
            "spec": job,
            "order": None,
            "event_bytes": 0,
            "request": inp,
            "payload": save(d / "payload.bin", values),
            "fields": fields,
            "stable": stable,
        }
        status = {
            "pid": 101 + i,
            "cpu": 2,
            "threads": 1,
            "entry": [0, 8064, 0],
            "exit": [0, 8064, 0],
            "detail": [],
        }
        receipt = {
            "id": name,
            "ordinal": i,
            "attempt": index["attempt"],
            "manifest": manifest_id,
            "build": sha(b"{}"),
            "launch": str(i) * 32,
            "pid": 101 + i,
            "start_ns": 10 * i + 1,
            "end_ns": 10 * i + 8,
            "elapsed_ns": 7,
            "rss_kib": 100,
            "status": status,
            "code": 0,
            "stderr": save(d / "stderr", b"DYN " + raw(status) + b"\n"),
            "stable": stable,
            "command": ["fixture"],
        }
        if corrupt:
            corrupt(i, record, receipt)
        rows.append(
            {
                "id": name,
                "state": "complete",
                "record": save(d / "record.json", record),
                "receipt": save(root / "receipts" / (name + ".json"), receipt),
            }
        )
    save(root / "index.json", index)
    return index


class Archive(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)

    def cli(self, code, *extra, scope="engineering", root=None):
        args = [sys.executable, "-m", "dynamics.recheck", str(root or self.root)]
        if scope:
            args.extend(["--scope", scope])
        run = subprocess.run([*args, *extra], capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, code, (run.stdout, run.stderr))
        if code != 2:
            result = json.loads(run.stdout)
            self.assertEqual(result["exit"], code)
            return result

    def test_golden(self):
        example(self.root)
        golden = json.loads(Path("dynamics/golden.json").read_text())
        res = self.cli(0, "--expect", golden["fixture_index"])
        self.assertEqual(res["equal_digest_pairs"], 1)
        self.assertEqual(self.cli(0, scope="inventory")["numerical"], False)
        self.cli(4, "--expect", "0" * 64)
        self.cli(3, scope="D5")
        self.cli(3, "--gate", "P.D1", scope="qualification")

    def test_usage(self):
        self.cli(2, scope=None)
        self.cli(2, "--scope", "inventory")
        self.cli(2, "--gate", "P.D1")
        self.cli(2, scope="qualification")
        self.cli(2, root=self.root / "missing")
        self.cli(3)

    def test_ulp(self):
        example(self.root, wrong=True)
        self.cli(1)
        self.cli(0, scope="inventory")

    def test_mixed(self):
        example(self.root, stop=True, wrong=True)
        self.cli(1)
        self.cli(3, scope="inventory")
        self.cli(3, scope="D2")

    def test_stop(self):
        idx = example(self.root, stop=True)
        self.cli(3)
        idx.update(state="complete", reason=None)
        save(self.root / "index.json", idx)
        self.cli(4)

    def test_padding(self):
        example(self.root, pad=-0.0)
        self.cli(4)

    def test_boundary(self):
        example(self.root, duplicate=1.0)
        self.cli(4)

    def test_forged(self):
        for fault in [
            lambda r, p: r.update(event_bytes=True),
            lambda r, p: r["fields"].pop(),
            lambda r, p: r["fields"][0].update(dtype=">f8"),
            lambda r, p: r.update(order="ab"),
            lambda r, p: p.update(pid=101),
            lambda r, p: p.update(launch="0" * 32),
            lambda r, p: p.update(ordinal=0),
            lambda r, p: p.update(end_ns=9),
            lambda r, p: p.update(stable="0" * 64),
        ]:
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                example(d, corrupt=lambda i, r, p, fault=fault: fault(r, p) if i == 1 else None)
                self.cli(4, root=d)

    def test_missing_receipts(self):
        example(self.root)
        (self.root / "receipts/1-toy.json").unlink()
        self.cli(4)

    def test_truncated(self):
        example(self.root)
        (self.root / "branches/0-toy/payload.bin").write_bytes(b"")
        self.cli(4)

    def test_link(self):
        example(self.root)
        (self.root / "extra").symlink_to("missing-target")
        self.cli(4)

    def test_bad_json(self):
        for value in [
            b'{"k":0,"k":1}',
            b'{"n":1e999}',
            b'{"n":NaN}',
            b"\xff",
            b"[" * 5000 + b"]" * 5000,
        ]:
            save(self.root / "index.json", value)
            self.cli(4)

    def test_exceptions(self):
        args = [str(self.root), "--scope", "inventory"]
        with (
            patch.object(recheck, "inspect", side_effect=RuntimeError("injected")),
            patch("builtins.print"),
        ):
            self.assertEqual(recheck.main(args), 2)
        with patch.object(recheck.json, "dumps", side_effect=OSError), patch("builtins.print"):
            self.assertEqual(recheck.main(args), 2)
        with patch.object(recheck, "inspect", side_effect=KeyboardInterrupt):
            self.assertRaises(KeyboardInterrupt, recheck.main, args)

    def test_gate_truth_table(self):
        good = dict.fromkeys(recheck.GATES, 0)
        for name in ("D2", "D3", "D4d", "D4o", "D5"):
            self.assertEqual(recheck.decide(name, None, good, True, True), 1)
            self.assertEqual(recheck.decide(name, None, good, False, True), 3)
            self.assertEqual(recheck.decide(name, None, good), 0)
            for prior in (1, 3):
                self.assertEqual(recheck.decide(name, None, {**good, "P.D1": prior}, True), 3)
        self.assertEqual(recheck.decide("qualification", "F.effects", {**good, "F.D1": 1}, True), 3)
        self.assertEqual(recheck.decide("qualification", "P.D1", {}, True, True), 1)


class Interfaces(unittest.TestCase):
    def test_layout(self):
        from dynamics import layout as writer

        g = json.loads(Path("dynamics/golden.json").read_text())
        self.assertEqual(recheck.events(), (g["order"], 253680))
        self.assertEqual(writer.ORDER, g["order"])
        self.assertEqual(sha(raw(writer.CASE)), g["case"])
        self.assertEqual(sha(raw(writer.plan())), g["plan"])
        self.assertEqual(len(writer.plan()), 240)
        self.assertEqual(list(writer.schedule()), list(recheck.calls()))
        for job in recheck.calls():
            packet = writer.request(job, b"" if job["path"] == "A" else None)
            fields, _, _, _ = recheck.expected(job, packet, {})
            self.assertEqual(fields, list(writer.outputs(job)))
            if job["path"] == "C":
                recheck.check_endpoint_request(packet, job)
            if job["path"] == "B":
                self.assertEqual(sha(packet), g["B_input"])

    def test_wire(self):
        g = json.loads(Path("dynamics/golden.json").read_text())
        x = bytes.fromhex(g["negative_three_and_half"])
        self.assertEqual(
            x, bytes([1]) + (-158).to_bytes(8, "little", signed=True) + bytes(19) + bytes([224])
        )
        header = bytes.fromhex(g["c160_add"])
        data = header + x + bytes.fromhex(g["negative_zero"]) * 63
        self.assertEqual(recheck.decode_frame(data, 160, 1, 64)[:2], [(-7 << 157, -158), (0, 0)])
        for invalid in (
            data[:-1],
            data + b"0",
            data[:11] + bytes([2]) + data[12:],
            data[:39] + bytes([1]) + data[40:],
            data[:12] + struct.pack("<q", -(2**63)) + data[20:],
        ):
            self.assertRaises(recheck.Integrity, recheck.decode_frame, invalid, 160, 1, 64)
