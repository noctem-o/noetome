"""Repeat every accepted full-trajectory edit, with no shared live process state."""

import json
import os
import subprocess
import sys
from pathlib import Path

from noetome.engine import Engine
from noetome.experiment import check_edit, prepare
from noetome.model import sha
from noetome.trace import numerical_digest
from scripts.verify import PILOTS, save


def repeat(root):
    cases = list(sorted(root.glob("branch-*.json")))
    if len(cases) != 48:
        raise ValueError("incomplete edit set")
    engine = Engine()
    rows = {}
    for case in cases:
        row = json.loads(case.read_text())
        ids = PILOTS[int(row["fixture"].split("-")[1])]
        e, donor = prepare(engine, ids, row["edit"], len(ids) - 1)
        a, info = engine.run(ids, "full", e)
        before, after = check_edit(e, donor)
        digest = numerical_digest(a)
        if (sha(before), sha(after), digest, info["order"]) != (
            row["before"],
            row["after"],
            row["numerical_sha256"],
            row["strict"]["order"],
        ):
            raise ValueError(case)
        rows[case.stem] = digest
    return {"pid": os.getpid(), "binary": engine.binary_hash, "digests": rows}


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if sys.argv[2] == "--sample":
        print(json.dumps(repeat(directory)))
    else:
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=False)
        pids = []
        for i in range(10):
            result = json.loads(
                subprocess.check_output([sys.executable, __file__, directory, "--sample"])
            )
            save(out / f"process-{i}.json", result)
            pids.append(result["pid"])
        if len(set(pids)) != 10:
            raise ValueError("expected ten fresh processes")
        save(out / "summary.json", {"status": "PASS", "processes": pids, "trajectories": 480})
