"""Fetch only the pinned public files. Never overwrite a local mismatch."""

import hashlib
import json
import subprocess
from pathlib import Path

lock = json.loads(Path("reference/weights.lock.json").read_text())
root = Path("data")
root.mkdir(exist_ok=True)
repo, rev = lock["repo"], lock["revision"]


def retrieve(name, url, limit):
    path = root / name
    if path.exists():
        if not path.is_file() or path.stat().st_size > limit:
            raise ValueError(f"bad local file: {path}")
        return path.read_bytes()
    return subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--max-time",
            "60",
            "--max-filesize",
            str(limit),
            "--proto",
            "=https",
            url,
        ]
    )


def keep(name, raw):
    path = root / name
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    print(hashlib.sha256(raw).hexdigest(), path)


raw = retrieve(
    "hf.json", f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", 1 << 20
)
metadata = json.loads(raw)
if (metadata["id"], metadata["sha"]) != (repo, rev):
    raise ValueError("wrong Hub revision")
keep("hf.json", raw)
for name, entry in lock["files"].items():
    rel = "stories260K/" + name
    (info,) = (f for f in metadata["siblings"] if f["rfilename"] == rel)
    if info["size"] != entry["size"] or any(info["lfs"][k] != v for k, v in entry.items()):
        raise ValueError(f"Hub metadata mismatch for {name}")
    data = retrieve(name, f"https://huggingface.co/{repo}/resolve/{rev}/{rel}", entry["size"])
    if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"file identity mismatch for {name}")
    keep(name, data)
