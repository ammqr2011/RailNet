"""How many threads numpy's BLAS (OpenBLAS, in numpy's wheels) may use for the host's work.

The linears run in RailNet's own kernels (or on the card), and the attention's products in
railnet/hostmath.py's (float64; OpenBLAS's kernel for the CPU changed their last bits from
machine to machine); numpy's BLAS is left with what is not float64 -- the inexact fp32
path's attention -- and the dense reference. Before, it did the host's small products --
attention's scores and weighted sums, a few times (4, 256) x (256, context) per layer and
token. OpenBLAS runs them on every core by default, and when
any core is busy -- another program, or this one's own background threads (the int8 LM
head's build, the plans built ahead, the tokenizer) -- its threads wait on each other. A
decode step's host work at 1,024 tokens of context, four cores: 20.8 ms idle, 143 ms with a
busy loop on one core, 596 ms beside a place-and-route run; on one thread 30-38 ms either
way (9.7-11.0 at 256 tokens, as on four). And the bits: one and two threads give the same
hidden states, three and four each others' (OpenBLAS splits a prefill's products by thread
count), so on one thread they did not depend on the machine's core count
(research/host_blas_threads.py, results/host_blas_threads.json) -- but they did on its kind
of CPU, which is why the products moved to hostmath.

``use_blas_threads()`` (called when a RailNetModel is made) sets RAILNET_BLAS_THREADS
threads, 1 by default; 0 leaves the BLAS alone, as does OPENBLAS_NUM_THREADS or
OMP_NUM_THREADS set by the user. Only OpenBLAS is handled; another BLAS is left as it is.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
from typing import Callable, Optional

_SETTERS = (
    "scipy_openblas_set_num_threads64_",
    "scipy_openblas_set_num_threads",
    "openblas_set_num_threads64_",
    "openblas_set_num_threads",
)
_GETTERS = tuple(name.replace("set_num", "get_num") for name in _SETTERS)
_state: dict = {}


def _openblas_libraries() -> list:
    import numpy

    here = os.path.dirname(numpy.__file__)
    found = []
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/maps", encoding="utf-8") as maps:
                found = [ln.split()[-1] for ln in maps if "openblas" in ln.lower()]
        except OSError:
            pass
    for pattern in ("numpy.libs/*openblas*", "numpy/.dylibs/*openblas*"):
        found += glob.glob(os.path.join(here, os.pardir, pattern))
    return list(dict.fromkeys(os.path.realpath(p) for p in found))


def _find() -> None:
    _state["setter"] = _state["getter"] = None
    for path in _openblas_libraries():
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for set_name, get_name in zip(_SETTERS, _GETTERS):
            fn = getattr(lib, set_name, None)
            if fn is not None:
                fn.argtypes, fn.restype = [ctypes.c_int], None
                _state["setter"] = fn
                get = getattr(lib, get_name, None)
                if get is not None:
                    get.argtypes, get.restype = [], ctypes.c_int
                    _state["getter"] = get
                return


def _setter() -> Optional[Callable[[int], None]]:
    if "setter" not in _state:
        _find()
    return _state["setter"]


def blas_threads() -> Optional[int]:
    """The threads OpenBLAS uses now; None where numpy's BLAS is not OpenBLAS."""
    if "setter" not in _state:
        _find()
    get = _state["getter"]
    return int(get()) if get is not None else None


def set_blas_threads(n: int) -> bool:
    """Let OpenBLAS use ``n`` threads; False where numpy's BLAS is not OpenBLAS."""
    fn = _setter()
    if fn is None:
        return False
    fn(max(1, int(n)))
    _state["threads"] = max(1, int(n))
    return True


def use_blas_threads() -> Optional[int]:
    """Apply RAILNET_BLAS_THREADS (default 1) unless the user set the BLAS's own thread
    count; returns the count set, or None when the BLAS is left alone."""
    if os.environ.get("OPENBLAS_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS"):
        return None
    try:
        n = int(os.environ.get("RAILNET_BLAS_THREADS", "1"))
    except ValueError:
        return None
    if n <= 0:
        return None
    if _state.get("threads") == n:
        return n
    return n if set_blas_threads(n) else None
