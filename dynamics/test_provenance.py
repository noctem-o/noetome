"""Small file-backed mapping fixtures. No library loading or worker launches."""

import io
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from . import mapped, provenance, recheck

SOURCE = {"dynamics/provenance.py": "a" * 64}


class RuntimeInventory(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.images = []
        self.modules = {}
        for role in (
            "math",
            "torch._C",
            "numpy._core._multiarray_umath",
            "numpy.linalg._umath_linalg",
            "libm.so.6",
            "liblapack.so.3.12.0",
            "libtorch_cpu.so",
            "libblas.so.3",
            "libunrelated.so",
        ):
            extension = not role.startswith("lib")
            file = Path(td.name) / (role.split(".")[-1] + ".test.so" if extension else role)
            file.write_bytes(role.encode())
            info = file.stat()
            self.images.append(mapped.Image(file, info.st_dev, info.st_ino, False))
            if extension:
                self.modules[file.name] = (role, (info.st_dev, info.st_ino))
        runtime = provenance.inventory(self.modules, self.images)
        self.build = dict.fromkeys(("python", "weights", "binaries", "promoted"))
        self.build.update(runtime=runtime, libraries=runtime["images"].copy())

    def test_selected_only(self):
        observed = self.build["runtime"]
        self.assertEqual(observed, provenance.inventory(self.modules, reversed(self.images)))
        self.assertEqual(len(observed["images"]), 8)
        self.assertNotIn("libunrelated.so", observed["images"])
        recheck.bind_runtime(self.build, SOURCE)

    def test_version_binding(self):
        old = self.build.copy()
        del old["runtime"]
        recheck.bind_runtime(old, {})
        with self.assertRaises(recheck.Integrity):
            recheck.bind_runtime(old, SOURCE)
        with self.assertRaises(recheck.Integrity):
            recheck.bind_runtime(self.build, {})
        for change in (
            lambda v: v.update(schema="unknown"),
            lambda v: v["extensions"].pop("math"),
            lambda v: v["extensions"].update(math="libm.so.6"),
            lambda v: v["images"].pop("liblapack.so.3.12.0"),
            lambda v: v["images"].update({"libtorch_cpu.so": "0" * 64}),
            lambda v: v["images"].update({"libunknown.so": "1" * 64}),
            lambda v: v["images"].update({f"libblas.so.{i}": "1" * 64 for i in range(33)}),
        ):
            build = deepcopy(self.build)
            change(build["runtime"])
            with self.assertRaises(recheck.Integrity):
                recheck.bind_runtime(build, SOURCE)

    def test_missing_or_ambiguous(self):
        for images in (
            self.images[1:],
            self.images + [self.images[0]],
            [i for i in self.images if "lapack" not in i.path.name],
        ):
            with self.assertRaises(ValueError):
                provenance.inventory(self.modules, images)
        with self.assertRaisesRegex(ValueError, "identity"):
            provenance.inventory(self.modules, [self.images[0]._replace(inode=0), *self.images[1:]])

    def test_bounded_maps(self):
        with (
            patch.object(Path, "open", return_value=io.BytesIO(b"0" * ((2 << 20) + 1))),
            self.assertRaisesRegex(ValueError, "too large"),
        ):
            mapped.executable_images()
