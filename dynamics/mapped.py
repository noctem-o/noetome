"""Small Linux file-identity primitive. Only inspect the current process."""

import hashlib
import os
import stat
from pathlib import Path
from typing import NamedTuple


class Image(NamedTuple):
    path: Path
    device: int
    inode: int
    deleted: bool


def executable_images():
    """Deduplicate executable file mappings. Never open a path from an archive."""
    limit = 2 << 20
    with Path("/proc/self/maps").open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("mapped image inventory too large")
    result = set()
    for line in raw.splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6 or b"x" not in fields[1] or not fields[5].startswith(b"/"):
            continue
        major, minor = fields[3].split(b":")
        dev = os.makedev(int(major, 16), int(minor, 16))
        name = os.fsdecode(fields[5])
        result.add(
            Image(
                Path(name.removesuffix(" (deleted)")), dev, int(fields[4]), name.endswith(" (deleted)")
            )
        )
    return sorted(result)


def digest(image, limit):
    """A path may have been replaced since mmap. Require the mapped device and inode."""
    if image.deleted:
        raise ValueError("deleted mapped image")
    with os.fdopen(os.open(image.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or (info.st_dev, info.st_ino) != (image.device, image.inode)
            or not 0 < info.st_size <= limit
        ):
            raise ValueError("unverifiable mapped image")
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
        if (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError("mapped image changed")
        return value
