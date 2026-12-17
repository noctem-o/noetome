"""Bounded executable-image inventory for a separate, synthetic CPU process.

No model input, measurement, registration or archive access. This samples
one import/init boundary. It cannot inventory later dlopen calls in workers.
"""

import json
import math
import os
import re
from pathlib import Path

from . import mapped

# Only CPU numerical backends, their runtimes and the observed CUDA-linked
# helper dependencies. The regular linked-library census remains separate.
BACKEND = re.compile(
    r"lib(?:m|blas|cblas|lapack|openblas|gfortran|quadmath|gomp|omp|iomp5|"
    r"torch|torch_cpu|torch_python|torch_global_deps|c10|cuda|cudart|cusolver)\.so(?:\.\d+)*"
)


def inventory(modules, images):
    extensions = {}
    selected = {}
    for image in images:
        name = image.path.name
        if name not in modules and not BACKEND.fullmatch(name):
            continue
        if name in selected or len(selected) >= 32:
            raise ValueError("ambiguous or excessive mapped image inventory")
        if name in modules:
            role, identity = modules[name]
            if identity != (image.device, image.inode):
                raise ValueError("extension mapping identity")
            extensions[role] = name
        selected[name] = image
    if len(extensions) != 4 or not any(name.startswith("liblapack.so") for name in selected):
        raise ValueError("incomplete CPU extension or LAPACK mappings")
    if not {"libm.so.6", "libtorch_cpu.so"} <= selected.keys():
        raise ValueError("missing CPU runtime mappings")
    remaining = 1 << 30
    hashes = {}
    for name, image in sorted(selected.items()):
        size = image.path.lstat().st_size
        hashes[name] = mapped.digest(image, min(size, remaining, 512 << 20))
        remaining -= size
    return {"schema": "noetome.dyn.maps.v1", "extensions": extensions, "images": hashes}


def probe():
    import numpy as np
    import torch

    if len(os.sched_getaffinity(0)) != 1 or os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("use scripts/cpu")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Force CPU initialization and the autograd helper without any model or RNG.
    torch.ones(2, dtype=torch.float64, device="cpu", requires_grad=True).sum().backward()
    modules = {}
    for module in (math, np._core._multiarray_umath, np.linalg._umath_linalg, torch._C):
        file = Path(module.__file__)
        info = file.stat()
        modules[file.name] = (module.__name__, (info.st_dev, info.st_ino))
    return inventory(modules, mapped.executable_images())


if __name__ == "__main__":
    print(json.dumps(probe(), sort_keys=True, separators=(",", ":")))
