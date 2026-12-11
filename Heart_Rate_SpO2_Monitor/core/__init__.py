"""Core modules for contactless rPPG BPM & SpO2 vital signs monitoring."""

import ctypes
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
if os.name == "nt":
    try:
        ctypes.cdll.msvcrt._putenv(b"OPENBLAS_NUM_THREADS=1")
        ctypes.cdll.msvcrt._putenv(b"OMP_NUM_THREADS=1")
    except Exception:
        pass
