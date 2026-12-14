"""Record the actual compiler invocation together with its inputs and product."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(args):
    marker = args.index("--")
    sources, cmd = args[:marker], args[marker + 1 :]
    out = Path(cmd[cmd.index("-o") + 1])
    record = {
        "command": cmd,
        "driver_sha256": digest(shutil.which(cmd[0])),
        "version": subprocess.check_output([cmd[0], "--version"], text=True).splitlines()[0],
        "inputs": {name: digest(name) for name in sources},
    }
    subprocess.run(cmd, check=True)
    record["sha256"] = digest(out)
    out.with_name(out.name + ".json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    build(sys.argv[1:])
