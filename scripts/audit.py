"""Compare signed header, every legacy offset, byte span and named tensor to R2."""

import json

from noetome.model import CHECKPOINT, HEADER, Model, sha
from reference.fp64 import weights

m, w = Model(), weights()
rows = []
# Independent literal offsets follow the pinned exporter sections, including tables.
starts = [
    28,
    131100,
    132380,
    214300,
    255260,
    296220,
    378140,
    379420,
    599580,
    819740,
    1039900,
    1040156,
    1048348,
    1056540,
]
seen = []
for key, arr in m.arrays.items():
    offset = 28 + arr.ctypes.data - m.flat.ctypes.data
    if not key.startswith("layers.") or key.startswith("layers.0."):
        seen.append(offset)
    row = dict(name=key, offset=offset, shape=arr.shape, count=arr.size, sha256=sha(arr.tobytes()))
    if not key.startswith("legacy."):
        if arr.shape != w[key].shape or arr.tobytes() != w[key].astype("<f4").tobytes():
            raise ValueError(f"storage mismatch {key}")
        row["pt"] = "bit-equal"
    rows.append(row)
seen.append(int(offset + arr.nbytes))
if seen != starts or len(rows) != 49 or sum(r["count"] for r in rows[:-2]) != 260032:
    raise ValueError(f"layout: {seen}")
if m.arrays["tok_embeddings.weight"].tobytes() != w["output.weight"].astype("<f4").tobytes():
    raise ValueError("tied output mismatch")
print(
    json.dumps(
        dict(
            checkpoint=CHECKPOINT,
            header=HEADER,
            learned=260032,
            tied=True,
            bytes=seen[-1],
            arrays=rows,
        ),
        indent=2,
    )
)
