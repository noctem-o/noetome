"""One fixed validation file, kept locally. No training or inference in this step."""

import hashlib
import subprocess
from pathlib import Path

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
PATH = Path("data/TinyStories-valid.txt")
SIZE = 19447282
SHA = "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"
URL = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/{PATH.name}"


def corpus(download=False):
    if PATH.exists() or not download:
        data = PATH.read_bytes()
    else:
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--max-filesize",
                str(SIZE),
                "--max-time",
                "120",
                "--retry",
                "3",
                URL,
            ]
        )
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError(f"{PATH} does not match the validation file at {REVISION}")
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        with PATH.open("xb") as f:
            f.write(data)
    return data


if __name__ == "__main__":
    corpus(download=True)
    print(SHA, PATH)
