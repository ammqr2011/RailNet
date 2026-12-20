"""compile_model(rails_policy="energy"): short rows start at 128 rails, long rows at the
requested count, and both stay lossless."""

import json

import numpy as np
import pytest

from railnet.compiler.model import SHORT_ROW_K, SHORT_ROW_RAILS, compile_model, verify_compiled
from tests.unit.test_compile_parallel import _write_safetensors


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("rails_policy")
    rng = np.random.default_rng(7)

    def w(*shape):
        return (np.round(rng.standard_normal(shape) * 40.0) / 512.0).astype(np.float32)

    tensors = {
        "model.layers.0.self_attn.q_proj.weight": w(8, 64),  # short rows
        "model.layers.0.mlp.down_proj.weight": w(2, SHORT_ROW_K + 8),  # long rows
    }
    st = root / "model.safetensors"
    _write_safetensors(st, tensors)
    (root / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}))
    return st


def _rails(out, manifest, name):
    entry = manifest["tensors"][name]
    return json.loads((out / entry["artifact"]).read_text())["rail_count"]


def test_energy_policy_starts_short_rows_at_128_rails(source, tmp_path):
    out = tmp_path / "energy"
    m = compile_model(
        str(source), out_dir=str(out), rails=256, verbose=False, rails_policy="energy"
    )
    assert m["compiler"]["rails_policy"] == "energy"
    assert _rails(out, m, "model.layers.0.self_attn.q_proj.weight") == SHORT_ROW_RAILS
    assert _rails(out, m, "model.layers.0.mlp.down_proj.weight") == 256
    assert verify_compiled(str(out))["ok"]


def test_energy_is_the_default(source, tmp_path):
    out = tmp_path / "default"
    m = compile_model(str(source), out_dir=str(out), rails=256, verbose=False)
    assert m["compiler"]["rails_policy"] == "energy"
    assert _rails(out, m, "model.layers.0.self_attn.q_proj.weight") == SHORT_ROW_RAILS


def test_fixed_policy_is_unchanged(source, tmp_path):
    out = tmp_path / "fixed"
    m = compile_model(str(source), out_dir=str(out), rails=256, verbose=False, rails_policy="fixed")
    assert m["compiler"]["rails_policy"] == "fixed"
    assert _rails(out, m, "model.layers.0.self_attn.q_proj.weight") == 256


def test_unknown_policy_is_refused(source, tmp_path):
    with pytest.raises(ValueError, match="rails_policy"):
        compile_model(str(source), out_dir=str(tmp_path / "x"), rails_policy="cheapest")
