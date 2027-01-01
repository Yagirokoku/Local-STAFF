# -*- coding: utf-8 -*-
""

import os as _os


if not _os.environ.get("OPENBLAS_NUM_THREADS"):
    _os.environ["OPENBLAS_NUM_THREADS"] = "2"

try:
    from .gpu import ort_gpu_setup as _ort_gpu_setup

    _ort_gpu_setup()
except Exception:
    pass
