"""Record both fixed development executions in a new private directory.

Run from the pinned repository root via scripts/cpu. No case or limit
arguments. The independent recheck is a separate, read-only command.
"""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import secrets
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import layout

BINARIES = ("build/fp64.so", "build/dyn-tangent", "build/dyn-mpfr")
THREADS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return layout.digest(data)


def publish(root, index):
    data = layout.encode(index)
    temporary = root / ".next"
    digest = write(temporary, data)
    temporary.replace(root / "index.json")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return digest


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args]).decode().strip()


def sources():
    if Path(__file__).resolve().parent.parent != Path.cwd():
        raise ValueError("run at repository root")
    base = layout.PARENT
    current = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", base, current)
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("commit the exact development build first")
    changes = git("diff", "--name-only", base, current).splitlines()
    if not changes or any(
        not name.startswith("dynamics/") and name != "docs/NOETOME-DYN-001B-REPORT.md"
        for name in changes
    ):
        raise RuntimeError("protected baseline or source identity")
    files = git(
        "ls-tree",
        "-r",
        "--name-only",
        current,
        "--",
        "dynamics",
        "noetome",
        "Makefile",
        "src/core.c",
        "src/core.h",
        "scripts/build.py",
        "scripts/cpu",
        "reference/weights.lock.json",
    ).splitlines()
    hashes = {}
    for name in files:
        path = Path(name)
        if path.is_symlink() or git("hash-object", "--no-filters", name) != git(
            "rev-parse", current + ":" + name
        ):
            raise RuntimeError("unbound source " + name)
        hashes[name] = file_hash(path)
    return {"commit": current, "tree": git("rev-parse", current + "^{tree}"), "files": hashes}


def toolchain(source):
    import numpy as np
    import torch

    cpu = list(os.sched_getaffinity(0))
    if (
        len(cpu) != 1
        or any(os.getenv(k) != "1" for k in THREADS)
        or os.getenv("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError("use scripts/cpu and CPU-only dispatch")
    driver = shutil.which("gcc")
    if not driver or Path(sys.executable).resolve() != Path(shutil.which("python")).resolve():
        raise RuntimeError("compiler or python identity")
    binaries = {}
    for name in BINARIES:
        rec = json.loads(Path(name + ".json").read_bytes())
        cmd = rec["command"]
        if (
            cmd[0] != "gcc"
            or cmd[cmd.index("-o") + 1] != name
            or rec["driver_sha256"] != file_hash(driver)
            or rec["sha256"] != file_hash(name)
            or rec["version"] != subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
            or any(source["files"].get(k) != v for k, v in rec["inputs"].items())
        ):
            raise RuntimeError("stale build " + name)
        binaries[name] = rec
    weights = {}
    for name, desc in json.loads(Path("reference/weights.lock.json").read_bytes())["files"].items():
        image = Path("data") / name
        weights[name] = file_hash(image)
        if weights[name] != desc["sha256"] or image.stat().st_size != desc["size"]:
            raise RuntimeError("locked data changed")
    words = np.fromfile("data/stories260K.bin", "<f4", offset=28)
    promoted = layout.digest(words.astype("<f8").tobytes())

    mpfr = ctypes.CDLL("libmpfr.so.6")
    mpfr.mpfr_get_version.restype = ctypes.c_char_p
    gmp = ctypes.c_char_p.in_dll(ctypes.CDLL("libgmp.so.10"), "__gmp_version").value
    model = next(
        x.split(":", 1)[1].strip()
        for x in Path("/proc/cpuinfo").read_text().splitlines()
        if x.startswith("model name")
    )
    env = {
        "cpu": cpu[0],
        "threads": 1,
        "os": platform.platform(),
        "machine": platform.machine(),
        "model": model,
        "python": sys.version,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "mpfr": mpfr.mpfr_get_version().decode(),
        "gmp": gmp.decode(),
    }

    # Resolve the linked dependencies of the actual CPU entry points,
    # including indirect dynamic dependencies of the installed Torch build.
    paths = set()
    for path in [*BINARIES, sys.executable, torch._C.__file__, np._core._multiarray_umath.__file__]:
        info = subprocess.check_output(["ldd", path], text=True)
        if "not found" in info:
            raise RuntimeError("missing dynamic library")
        paths.update(Path(item).resolve() for item in info.split() if item.startswith("/"))
    libs = {}
    for path in sorted(paths):
        digest = file_hash(path)
        if path.name in libs and libs[path.name] != digest:
            raise RuntimeError("ambiguous library name")
        libs[path.name] = digest
    # Record a separate import/init probe. It does not touch the measured graph.
    runtime = json.loads(
        subprocess.check_output([sys.executable, "-m", "dynamics.provenance"], timeout=60)
    )
    for name, digest in runtime["images"].items():
        if libs.setdefault(name, digest) != digest:
            raise RuntimeError("linked and mapped image conflict " + name)
    return env, {
        "runtime": runtime,
        "binaries": binaries,
        "weights": weights,
        "promoted": promoted,
        "libraries": libs,
        "python": file_hash(sys.executable),
    }


def manifest():
    source = sources()
    env, build = toolchain(source)
    return {
        "schema": layout.SCHEMA,
        "role": "development",
        "case": layout.CASE,
        "plan": layout.plan(),
        "parent": layout.PARENT,
        "environment": env,
        "source": source,
        "build": build,
    }


def command(path, request_sha):
    return {
        "A": ["build/dyn-tangent", request_sha],
        "B": ["python", "-m", "dynamics.ad"],
        "C": ["build/dyn-mpfr"],
        "N": ["python", "-m", "dynamics.native"],
    }[path]


def execute(folder, cmd):
    """wait4 charges this child only. Publish partial bytes on interrupted wait."""
    interrupted = False
    with (
        (folder / "request.bin").open("rb") as packet,
        (folder / "payload.bin").open("xb") as data,
        (folder / "stderr").open("xb") as log,
    ):
        start = time.time_ns()
        tick = time.monotonic_ns()
        with subprocess.Popen(cmd, stdin=packet, stdout=data, stderr=log) as child:
            try:
                pid, raw, usage = os.wait4(child.pid, 0)
            except KeyboardInterrupt:
                interrupted = True
                try:
                    os.kill(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                pid, raw, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(raw)
            elapsed = time.monotonic_ns() - tick
            end = time.time_ns()
        for f in (data, log):
            os.fsync(f.fileno())
    facts = {
        "pid": pid,
        "start_ns": start,
        "end_ns": end,
        "elapsed_ns": elapsed,
        "rss_kib": usage.ru_maxrss,
        "code": child.returncode,
        "stderr": file_hash(folder / "stderr"),
        "command": cmd,
    }
    return facts, interrupted


def record(root, index, build_hash, i, spec, native):
    row = index["rows"][i]
    label = row["id"]
    folder = root / "branches" / label
    path = spec["path"]
    folder.mkdir()
    sha = write(folder / "request.bin", layout.request(spec, native))
    receipt = {
        "id": label,
        "attempt": index["attempt"],
        "manifest": index["manifest"],
        "ordinal": i,
        "launch": secrets.token_hex(16),
        "build": build_hash,
        "stable": None,
        "status": None,
    }
    dest = root / "receipts" / (label + ".json")
    info, interrupted = execute(folder, command(path, sha))
    receipt.update(info)
    try:
        if interrupted:
            raise KeyboardInterrupt
        if info["code"]:
            raise RuntimeError("child " + label + " exited " + str(info["code"]))
        status = [x[4:] for x in (folder / "stderr").read_bytes().splitlines() if x.startswith(b"DYN ")]
        if len(status) != 1:
            raise RuntimeError("missing or ambiguous child status")
        receipt["status"] = json.loads(status[0])
        if receipt["status"]["pid"] != receipt["pid"]:
            raise RuntimeError("child PID")
        payload = (folder / "payload.bin").read_bytes()
        fields = layout.describe(spec, payload)
        order = layout.ORDER if path in ("A", "N") else None
        stable = layout.stable(layout.CASE, spec, order, sha, fields)
        rec = {
            "id": label,
            "manifest": index["manifest"],
            "spec": spec,
            "order": order,
            "event_bytes": layout.EVENT_BYTES if order else 0,
            "request": sha,
            "payload": layout.digest(payload),
            "fields": fields,
            "stable": stable,
        }
        record_hash = write(folder / "record.json", layout.encode(rec))
        receipt["stable"] = stable
    finally:
        receipt_hash = write(dest, layout.encode(receipt))
    row.update(state="complete", receipt=receipt_hash, record=record_hash)
    return payload if path == "N" else None


def perform(root, m):
    from .compare import analyse

    root.mkdir(mode=0o700)
    for part in ("branches", "receipts"):
        (root / part).mkdir()
    manifest_sha = write(root / "manifest.json", layout.encode(m))
    build_hash = layout.digest(layout.encode(m["build"]))
    rows = [{"id": label, "state": "planned", "record": None, "receipt": None} for label in m["plan"]]
    index = {
        "attempt": secrets.token_hex(16),
        "schema": layout.SCHEMA,
        "manifest": manifest_sha,
        "state": "open",
        "reason": None,
        "rows": rows,
        "analysis": None,
    }
    publish(root, index)
    phase = "error"
    try:
        source = list(layout.schedule())
        native = None
        for i, row in enumerate(rows):
            row["state"] = "running"
            publish(root, index)
            native = record(root, index, build_hash, i, source[i % len(source)], native)
            publish(root, index)
        phase = "analysis"
        if m != manifest():
            raise RuntimeError("source, environment or build changed during measurement")
        analysis = analyse(root)
        index.update(analysis=analysis, state="complete")
        return publish(root, index)
    except (Exception, KeyboardInterrupt) as error:
        for row in rows:
            if row["state"] == "running":
                row["state"] = "error"
        index.update(
            state="interrupted",
            reason="interrupt" if isinstance(error, KeyboardInterrupt) else phase,
            analysis=None,
        )
        publish(root, index)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination", type=Path, help="new directory outside the worktree")
    target = parser.parse_args().destination.absolute()
    if target.exists() or target.is_symlink() or target.resolve().is_relative_to(Path.cwd()):
        parser.error("require a new private directory outside the checkout")
    os.umask(0o077)
    try:
        digest = perform(target, manifest())
    except KeyboardInterrupt:
        print("development interrupted", file=sys.stderr)
        return 3
    except Exception as error:  # noqa: BLE001 - worker failures are retained as interrupted runs
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"index": digest, "scope": "recording", "branches": len(layout.plan())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
