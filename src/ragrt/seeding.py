"""Global seeding for reproducibility.

Seeds Python's ``random`` and, if they are installed, NumPy and PyTorch (used
from Phase 1 on). LLM sampling is made reproducible separately: every request
carries an explicit ``seed`` and responses are cached on disk, because GPU
inference is not bit-identical across CUDA and Metal even with a fixed seed.
"""

from __future__ import annotations

import importlib
import os
import random


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    # Only affects child processes (the current interpreter's hash seed is fixed
    # at start-up), but keeps subprocess-based steps consistent.
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        np = importlib.import_module("numpy")
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        torch = importlib.import_module("torch")
        torch.manual_seed(seed)
    except ImportError:
        pass
