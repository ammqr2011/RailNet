"""Op unit testleri (PHASE 2: executorun kullandigi sozlesmeler)."""

import numpy as np


def test_qk_norm_per_head():
    from railnet_runtime import ops

    rng = np.random.default_rng(0)
    x = (rng.standard_normal((1, 2, 8)) + 2).astype(np.float32)
    w = (np.abs(rng.standard_normal(4)).astype(np.float32) + 0.5)
    got = ops.qk_norm_heads(x, w)
    ref = np.concatenate([ops.rms_norm(x[..., :4], w), ops.rms_norm(x[..., 4:], w)], axis=-1)
    assert np.allclose(got, ref, atol=1e-6)


def test_qk_norm_flat_fallback():
    from railnet_runtime import ops

    rng = np.random.default_rng(1)
    x = (rng.standard_normal((1, 2, 4)) + 2).astype(np.float32)
    w = (np.abs(rng.standard_normal(4)).astype(np.float32) + 0.5)
    assert np.allclose(ops.qk_norm_heads(x, w), ops.rms_norm(x, w))


def test_gqa_broadcast():
    from railnet_runtime import attention as _attn

    rng = np.random.default_rng(2)
    q = rng.standard_normal((1, 4, 3, 8)).astype(np.float32)
    k = rng.standard_normal((1, 1, 3, 8)).astype(np.float32)
    s = _attn.sdpa_scores(q, k)
    assert s.shape == (1, 4, 3, 3)
    ref = q @ np.repeat(k, 4, axis=1).transpose(0, 1, 3, 2)
    assert np.allclose(s, ref, atol=1e-5)
