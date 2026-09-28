"""
Generic RailNet compiler — dtype-dispatched.

Usage:
  compiler.compile_tensor(tensor, dtype="bf16", rails=256, max_terms=3, exact=True)
"""

from __future__ import annotations

import numpy as np

from railnet.core import RailTensor, Shape
from railnet.dtypes import get_dtype
from railnet.rails._analysis import analyze_unique_values
from railnet.rails._compile import compile_exact_routes_exhaustive
from railnet.rails._optimize import learn_basis
from railnet.rails.codec import use_codec

# Float formats the rail compiler learns bases in (railnet/rails/codec.py).
FLOAT_RAIL_DTYPES = ("bf16", "fp16")

# Default basis size and route length, chosen by research/rails_tradeoff.py on Gemma3 1B
# (results/rails_tradeoff.json, docs/RAILS.md): at 256 rails every weight routes in at
# most 3 terms losslessly, with ~16-25% fewer terms per weight than 96 rails with 4 --
# less CPU Stage A work, and one fewer Stage A lane per card tile.
DEFAULT_RAILS = 256
DEFAULT_MAX_TERMS = 3


class RailNetCompiler:
    def __init__(self, model: str = "generic", default_dtype: str = "bf16"):
        self.model = model
        self.default_dtype = default_dtype

    def compile_tensor(
        self,
        raw: np.ndarray,
        dtype: str | None = None,
        rails: int = DEFAULT_RAILS,
        max_terms: int = DEFAULT_MAX_TERMS,
        exact: bool = True,
        name: str = "unknown",
        shape: tuple | Shape | None = None,
        max_iters: int = 300,
        exact_stop: str | bool = "best",
        refine_iters: int | None = None,
    ) -> RailTensor:
        dtype = dtype or self.default_dtype
        dtype_lower = dtype.lower()
        if dtype_lower == "int8":
            from railnet.compiler.int8 import compile_int8_tensor

            int8_rails = rails if rails <= 64 else 32
            int8_terms = min(max_terms, 3)
            return compile_int8_tensor(
                raw=raw,
                rails=int8_rails,
                max_terms=int8_terms,
                name=name,
                shape=shape,
                exact=exact,
            )

        if dtype_lower not in FLOAT_RAIL_DTYPES:
            status = get_dtype(dtype_lower).info.status
            raise NotImplementedError(
                f"compile_tensor dtype={dtype} is {status} — only "
                f"{', '.join(FLOAT_RAIL_DTYPES)} and int8 supported"
            )
        # Rails, targets and exactness in the tensor's own 16-bit format.
        with use_codec(dtype_lower) as codec:
            return self._compile_float(
                raw,
                codec,
                dtype_lower,
                rails,
                max_terms,
                exact,
                name,
                shape,
                max_iters,
                exact_stop,
                refine_iters,
            )

    def _compile_float(
        self,
        raw,
        codec,
        dtype,
        rails,
        max_terms,
        exact,
        name,
        shape,
        max_iters,
        exact_stop,
        refine_iters,
    ) -> RailTensor:
        # raw: the format's bit patterns (uint16), fp16 values, or float values to encode
        raw = np.asarray(raw)
        if raw.dtype == np.uint16:
            bits_raw = raw.reshape(-1)
        elif raw.dtype == np.float16 and codec.name == "fp16":
            bits_raw = raw.reshape(-1).view(np.uint16)
        elif raw.dtype in (np.float32, np.float64):
            bits_raw = codec.encode_array(raw.reshape(-1))
        else:
            bits_raw = np.asarray(raw, dtype=np.uint16).reshape(-1)

        # learn basis
        bits, counts, vals = analyze_unique_values(bits_raw)

        # coordinate descent learning pipeline
        extra = {} if refine_iters is None else {"refine_iters": int(refine_iters)}
        learned = learn_basis(
            vals,
            bits,
            counts,
            rails,
            max_terms,
            max_iters=max_iters,
            exact_stop=exact_stop,
            **extra,
        )
        rails_arr = learned["rails"]

        # exhaustive compile
        table = compile_exact_routes_exhaustive(bits, rails_arr, max_terms)
        cov = sum(1 for b in bits if int(b) in table)
        ok = cov == len(bits)

        if exact and not ok:
            raise RuntimeError(f"exact compilation failed: {cov}/{len(bits)} with rails={rails}")

        # resolve shape
        if shape is None:
            shape = Shape((len(bits_raw),))
        elif isinstance(shape, tuple):
            shape = Shape(shape)

        return RailTensor(
            name=name,
            shape=shape,
            dtype=dtype,
            rail_count=int(rails),
            max_terms=int(max_terms),
            rails_bits=rails_arr,
            routes=table,
            route_ids=bits_raw,
        )

    def compile(
        self,
        path: str,
        out_dir: str = "compiled",
        dtype: str | None = None,
        rails: int = DEFAULT_RAILS,
        max_terms: int = DEFAULT_MAX_TERMS,
        **kwargs,
    ) -> dict:
        """Compile a safetensors file into a RailNet artifact directory."""
        from railnet.compiler.model import compile_model

        return compile_model(
            path,
            out_dir=out_dir,
            dtype=dtype or self.default_dtype,
            rails=rails,
            max_terms=max_terms,
            **kwargs,
        )
