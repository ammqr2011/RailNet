"""RailNetCompiler.compile_tensor's dtype dispatch (README's documented single-tensor API)."""

import numpy as np
import pytest

from railnet.compiler.compiler import RailNetCompiler
from railnet.core.tensor import RailTensor
from railnet.dtypes.bf16 import fp32_array_to_bf16_bits


def test_compile_tensor_bf16_dispatch():
    rng = np.random.default_rng(0)
    weights = rng.normal(0, 0.1, size=(4, 4)).astype(np.float32)
    bits = fp32_array_to_bf16_bits(weights)

    tensor = RailNetCompiler().compile_tensor(
        bits, dtype="bf16", rails=16, max_terms=3, name="t", shape=(4, 4)
    )

    assert isinstance(tensor, RailTensor)
    assert tensor.dtype == "bf16"
    assert tuple(tensor.shape.dims) == (4, 4)


def test_compile_tensor_int8_dispatch():
    rng = np.random.default_rng(1)
    weights = rng.integers(-128, 128, size=(8, 8), dtype=np.int8)

    tensor = RailNetCompiler().compile_tensor(
        weights, dtype="int8", rails=32, max_terms=3, name="t8", shape=(8, 8)
    )

    assert isinstance(tensor, RailTensor)


def test_compile_tensor_unsupported_dtype_raises_clear_error():
    """Regression test: the dtype_lower != 'bf16' branch used to reference an
    undefined variable `dt` and raised NameError instead of the intended
    NotImplementedError -- so calling compile_tensor with any dtype other
    than bf16/int8 threw the wrong exception type with no useful message. fp16 has
    compiled since the rail codecs (tests/unit/test_fp16_compile.py); fp32 still
    does not."""
    with pytest.raises(NotImplementedError, match="fp32"):
        RailNetCompiler().compile_tensor(
            np.zeros(4, dtype=np.uint16), dtype="fp32", name="t", shape=(4,)
        )


def test_compile_tensor_without_dtype_uses_the_compiler_default():
    """dtype=None is the signature's default; it used to reach ``None.lower()``."""
    bits = fp32_array_to_bf16_bits(np.array([0.5, -0.25, 1.0, 0.0], dtype=np.float32))

    tensor = RailNetCompiler(default_dtype="bf16").compile_tensor(
        bits, rails=8, max_terms=2, name="t", shape=(4,)
    )

    assert tensor.dtype == "bf16"
