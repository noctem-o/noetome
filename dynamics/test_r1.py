"""Audit regressions on synthetic development-format packets, without model execution."""

import os
import stat
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import layout, mapped, recheck
from .test_contract import example
from .test_roundtrip import c_fixture, fp_fixture


def fp_rows(path, *edits):
    spec = next(s for s in layout.schedule() if s["path"] == path)
    packet = bytearray(fp_fixture(spec))
    offsets = {f["name"]: f["offset"] for f in layout.describe(spec, packet)}
    for name, element, value in edits:
        struct.pack_into("<d", packet, offsets[name] + 8 * element, value)
    return recheck.check_fp_rows(recheck.expected(spec, b"", None)[0], bytes(packet))[1]


class CompletedBranch(unittest.TestCase):
    def test_slope(self):
        for path in "AB":
            self.assertFalse(fp_rows(path))
            self.assertIn("slope/e5", fp_rows(path, ("slope", 0, 999999.0)))
            self.assertIn(
                "slope/alternating", fp_rows(path, ("push/alternating/logits", 3 * 512 + 19, 1.0))
            )
            self.assertIn("slope/zero", fp_rows(path, ("slope", 2, 1.0)))

    def test_after_and_pre(self):
        for path in "AB":
            self.assertIn("write/e5", fp_rows(path, ("after", 5, 0.0)))
            self.assertIn(
                "write/alternating", fp_rows(path, ("push/alternating/residual.pre", 960, 0.0))
            )
            # Agreement between two wrong values must not erase the literal direction.
            self.assertIn(
                "write/e5", fp_rows(path, ("after", 5, 3.0), ("push/e5/residual.pre", 965, 3.0))
            )

    def test_before(self):
        for path in "AB":
            self.assertIn("before", fp_rows(path, ("before", 0, 42.0)))

    def test_conditional(self):
        self.assertIn("conditional/e5", fp_rows("B", ("conditional/e5/logits", 3 * 512, 12345.0)))
        self.assertIn("conditional/zero", fp_rows("B", ("conditional/zero/ffn.w3", 3439, 1.0)))
        self.assertIn(
            "conditional/alternating", fp_rows("B", ("conditional/alternating/attention.q", 1279, 1.0))
        )
        # Arithmetic controls admit either zero sign. Byte copies and repeats are separate.
        self.assertFalse(fp_rows("B", ("conditional/e5/logits", 3 * 512, -0.0)))


def controls(path, detail, entry=(0, 0x1F80, 0), exit_state=(0, 0x1F80, 0)):
    spec = next(s for s in layout.schedule() if s["path"] == path)
    return recheck.child_controls(spec, {"entry": entry, "exit": exit_state, "detail": detail})


class Receipts(unittest.TestCase):
    def setUp(self):
        self.a = [44, 16, 3440]
        self.inner = [0, 0x1F80, 0, 0, 0x1FA2, 32]

    def test_sse_subset_of_combined(self):
        for bit in (1, 4, 8, 16, 32):
            with self.assertRaisesRegex(recheck.Integrity, "MXCSR exception"):
                controls("A", self.a, exit_state=(0, 0x1F80 | bit, 0))
        for mxcsr, flags in ((0x1F80, 32), (0x1F82, 0), (0x1FA2, 32), (0x1F90, 48)):
            self.assertFalse(controls("A", self.a, exit_state=(0, mxcsr, flags)))
        self.assertEqual(controls("A", self.a, entry=(0, 0x1F82, 0)), [])
        for mxcsr, flags in ((0x1F81, 33), (0x1F80, 4), (0x1F88, 8)):
            self.assertEqual(controls("A", self.a, exit_state=(0, mxcsr, flags)), ["FP-policy"])

    def test_fp_domain_and_policy(self):
        for triple in [(7, 8064, 0), (0, 8064, 2), (0, 65536, 0), (0, 8064, 64)]:
            with self.assertRaisesRegex(recheck.Integrity, "FP representation"):
                controls("A", self.a, entry=triple)
        for triple in [(0x800, 8064, 0), (0, 0x5F80, 0), (0, 0x1FC0, 0), (0, 0x9F80, 0)]:
            self.assertEqual(controls("A", self.a, exit_state=triple), ["FP-policy"])
        self.assertEqual(controls("A", self.a, entry=(0, 8064, 32)), ["uncleared"])

    def test_inner_native(self):
        detail = [253680, *self.inner, *self.inner, 1, 1]
        self.assertFalse(controls("N", detail))
        for i in (1, 4, 7, 10):
            bad = detail.copy()
            bad[i + 1] |= 1
            with self.assertRaisesRegex(recheck.Integrity, "MXCSR exception"):
                controls("N", bad)
        for i, name in ((3, "plain"), (9, "full")):
            bad = detail.copy()
            bad[i] = 32
            self.assertEqual(controls("N", bad), ["uncleared-" + name])
        detail[3] = detail[9] = 32
        self.assertEqual(controls("N", detail), ["uncleared-plain", "uncleared-full"])

    def test_task_counts(self):
        for pair in ([1, 0], [2, 1]):
            self.assertFalse(controls("B", [3, 6, 1, 1, *pair]))
        for pair in ([64, 0], [2, 0], [0, 0], [1, 1], [3, 2], [64, 63]):
            with self.assertRaisesRegex(recheck.Integrity, "transform status"):
                controls("B", [3, 6, 1, 1, *pair])

    def test_mpfr_flag_domain(self):
        for flags in range(64):
            self.assertEqual(
                controls("C", [160, 0, 0, flags, 1, 1, 1, 1]), ["MPFR-status"] if flags & ~8 else []
            )
        for flags in (64, 72, 1 << 32):
            with self.assertRaisesRegex(recheck.Integrity, "undefined MPFR"):
                controls("C", [160, 0, 0, flags, 1, 1, 1, 1])


class Continuity(unittest.TestCase):
    def test_fp_all_roles(self):
        for path, role in (
            ("N", "primal"),
            ("B", "primal"),
            ("A", "push/e5"),
            ("B", "push/alternating"),
            ("B", "conditional/zero"),
        ):
            with self.subTest(path=path, role=role):
                self.assertIn(
                    role + "/post-pre/3/0",
                    fp_rows(path, (role + "/residual.pre", (3 * 5 + 1) * 64, 1.0)),
                )
                self.assertIn(
                    role + "/post-pre/0/3", fp_rows(path, (role + "/residual.post", 3 * 64 + 63, -0.0))
                )
                self.assertIn(role + "/embedding-pre/1", fp_rows(path, (role + "/embedding", 64, -0.0)))
        self.assertIn("primal/embedding-pre/3", fp_rows("N", ("primal/residual.pre", 960, 1.0)))

    def test_write_signs(self):
        self.assertIn("after-copy/e5", fp_rows("A", ("after", 0, -0.0)))
        self.assertIn("before-copy/zero", fp_rows("B", ("before", 128, -0.0)))
        for path in "AB":
            self.assertFalse(fp_rows(path))

    def test_mpfr_copies(self):
        schedule = {s["key"]: s for s in layout.schedule()}
        for p in (160, 256, 384):
            key = f"C{p}"
            anchor = c_fixture(schedule[key])
            width = 9 + p // 8
            for name in (key, key + "-e5-0m"):
                job = schedule[name]
                args = layout.request(job)
                base = None if name == key else anchor
                raw = c_fixture(job)
                self.assertFalse(recheck.check_c(job, args, raw, base))
                for offset, expected in [(64, "embedding-pre/1"), (256 + 16 * 64, "post-pre/3/0")]:
                    data = bytearray(raw)
                    data[11 + offset * width] = 1  # opposite sign on canonical zero
                    self.assertIn(expected, recheck.check_c(job, args, bytes(data), base))


class IncompleteFiles(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.analysis = self.root / "analysis"

    def test_analysis_types(self):
        self.analysis.mkdir()
        (self.analysis / "0.json").write_bytes(b"{")
        recheck.unpublished(self.root, {"analysis"})
        for create in (
            lambda p: p.mkdir(),
            lambda p: p.symlink_to("missing-target"),
            os.mkfifo,
            lambda p: os.link(self.analysis / "0.json", p),
        ):
            with self.subTest(create=create):
                item = self.analysis / "1.json"
                create(item)
                with self.assertRaises(recheck.Integrity):
                    recheck.unpublished(self.root, {"analysis"})
                if stat.S_ISDIR(item.lstat().st_mode):
                    item.rmdir()
                else:
                    item.unlink()
        (self.analysis / "unexpected").touch()
        with self.assertRaisesRegex(recheck.Integrity, "unexpected entry"):
            recheck.unpublished(self.root, {"analysis"})

    def test_next(self):
        item = self.root / ".next"
        item.write_bytes(b"{")
        self.assertEqual(recheck.inspect(self.root, "inventory")[0], 3)
        item.unlink()
        item.mkdir()
        with self.assertRaises(recheck.Integrity):
            recheck.inspect(self.root, "engineering")

    def test_no_index(self):
        for name in ("index.json", ".next", "branches", "receipts", "manifest.json", "other"):
            link = self.root / name
            link.symlink_to("missing-target")
            with self.assertRaises(recheck.Integrity):
                recheck.inspect(self.root, "inventory")
            link.unlink()

    def test_wrong_and_interrupted(self):
        example(self.root, stop=True, wrong=True)
        self.assertEqual(recheck.inspect(self.root, "engineering")[0], 1)
        self.assertEqual(recheck.inspect(self.root, "D2")[0], 3)
        (self.root / "branches/0-toy/stderr").unlink()
        for scope in ("engineering", "inventory", "D2"):
            with self.assertRaisesRegex(recheck.Integrity, "missing entry in 0-toy"):
                recheck.inspect(self.root, scope)

    def test_dangling_root(self):
        bad = self.root / "link"
        bad.symlink_to("missing-target")
        for path in (bad, bad / "archive"):
            with self.assertRaisesRegex(recheck.Integrity, "unsafe root"):
                recheck.inspect(path, "engineering")

    def test_completed_file_type(self):
        for stop in (False, True):
            for create in (
                lambda p: p.symlink_to("missing-target"),
                os.mkfifo,
                lambda p: os.link(p.with_name("request.bin"), p),
            ):
                with self.subTest(stop=stop, create=create), tempfile.TemporaryDirectory() as name:
                    d = Path(name)
                    example(d, stop=stop, wrong=True)
                    item = d / "branches/0-toy/stderr"
                    item.unlink()
                    create(item)
                    with self.assertRaisesRegex(recheck.Integrity, "unexpected entry|unsafe file"):
                        recheck.inspect(d, "engineering")

    def test_unfinished_call(self):
        idx = example(self.root, stop=True)
        idx["rows"][1]["state"] = "running"
        (self.root / "index.json").write_bytes(recheck.canon(idx))
        branch = self.root / "branches/1-toy"
        branch.mkdir()
        (branch / "payload.bin").write_bytes(b"partial")
        self.assertEqual(recheck.inspect(self.root, "inventory")[0], 3)
        (branch / "stderr").symlink_to("missing-target")
        with self.assertRaisesRegex(recheck.Integrity, "unexpected entry"):
            recheck.inspect(self.root, "inventory")


class HostReplay(unittest.TestCase):
    def test_profile(self):
        image = mapped.Image(Path("libm.so.6"), 1, 2, False)
        recorded = {"libm.so.6": "a" * 64}
        for images, seen, state in [
            ([image], "a", "match"),
            ([image], "b", "mismatch"),
            ([], "a", "unavailable"),
            ([image, image], "a", "unavailable"),
        ]:
            with (
                patch.object(mapped, "executable_images", return_value=images),
                patch.object(mapped, "digest", return_value=seen * 64),
            ):
                self.assertEqual(recheck.libm_profile(recorded)["status"], state)
        with patch.object(mapped, "executable_images", side_effect=PermissionError):
            self.assertEqual(recheck.libm_profile(recorded)["status"], "unavailable")

    def test_file_identity(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test"
            p.write_bytes(b"synthetic mapping")
            info = p.stat()
            img = mapped.Image(p, info.st_dev, info.st_ino, False)
            self.assertEqual(mapped.digest(img, 64), recheck.hexd(p.read_bytes()))
            for bad in (img._replace(deleted=True), img._replace(inode=0), img._replace(device=0)):
                with self.assertRaises(ValueError):
                    mapped.digest(bad, 64)
            with self.assertRaises(ValueError):
                mapped.digest(img, 1)

    def test_selective_replay(self):
        n, a = list(layout.schedule())[:2]
        native = fp_fixture(n)
        request = layout.request(a, native)
        tape = recheck.separate(recheck.expected(n, b"", None)[0], native)
        status = {"detail": [44, 16, 3440], "entry": [0, 8064, 0], "exit": [0, 8064, 0]}
        for state in ("mismatch", "unavailable", "match"):
            replay = {"status": state, "checked": [], "blocked": []}

            # Zero-filled synthetic factors are wrong in both groups.
            def verify(replay=replay):
                return recheck.collect(
                    {"0": {"native": native, "N": tape}},
                    "0-A",
                    a,
                    fp_fixture(a),
                    request,
                    status,
                    "engineering",
                    replay,
                )

            if state == "match":
                self.assertEqual(verify(), ["radius_inverse", "final_inverse", "phase", "sigmoid"])
                self.assertEqual(replay["checked"], ["0-A/phase", "0-A/sigmoid"])
            else:
                with (
                    patch.object(recheck.math, "pow", side_effect=AssertionError),
                    patch.object(recheck.math, "exp", side_effect=AssertionError),
                ):
                    self.assertEqual(verify(), ["radius_inverse", "final_inverse"])
                self.assertEqual(replay["blocked"], ["0-A/phase", "0-A/sigmoid"])
                self.assertFalse(replay["checked"])


class ZeroSigns(unittest.TestCase):
    def test_numeric_zero_and_prefix(self):
        plan = {s["key"]: s for s in layout.schedule()}
        job = plan["C160-zero-8m"]
        anchor = c_fixture(plan["C160"])
        data = bytearray(c_fixture(job))
        last = 29679
        data[11 + 29 * last] = 1
        status = {"detail": [160, 1, 1, 8, 1, 1, 1, 1], "entry": [0, 8064, 0], "exit": [0, 8064, 0]}
        notes = {}
        issues = recheck.collect(
            {"0": {"C160": anchor}},
            "0-C160-zero-8m",
            job,
            bytes(data),
            layout.request(job),
            status,
            "engineering",
            zero_signs=notes,
        )
        self.assertEqual(issues, [])
        self.assertEqual(notes, {"0-C160-zero-8m": {"count": 1, "first": last}})
        # The earlier prefix is separately required to be bit-identical.
        data[11 + 29 * (29680 - 2048)] = 1
        self.assertEqual(recheck.check_c(job, layout.request(job), data, anchor), ["prefix/21"])
        # A nonzero discrepancy remains adverse even alongside a sign change.
        data[11 + 29 * last + 28] = 0x80
        self.assertIn("active-zero", recheck.check_c(job, layout.request(job), data, anchor))
