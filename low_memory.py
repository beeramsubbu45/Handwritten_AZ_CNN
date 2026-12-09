"""
low_memory.py
-------------
Imported FIRST by every script (before numpy / tensorflow).

On laptops with little RAM, NumPy's OpenBLAS library starts one thread per
CPU core and each thread reserves its own memory buffer. That can fail with:
    "OpenBLAS error: Memory allocation still failed after 10 retries"
Limiting the libraries to a small number of threads fixes this and uses
much less memory. Training is only slightly slower.
"""
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")        # hide TensorFlow info messages
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")       # hide the oneDNN notice
