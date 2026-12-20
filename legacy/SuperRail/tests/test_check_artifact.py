"""Artifact butunluk testi (header/offset/sha; decode yok, hizli).

Gercek model dosyalarini kullanir; yoksa skip.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not (ROOT / "model_data").exists(), reason="model_data yok")
@pytest.mark.skipif(not (ROOT / "full_artifact").exists(), reason="full_artifact yok")
def test_full_artifact_integrity():
    from railnet_super_rail.check_artifact import check_artifact

    result = check_artifact(ROOT / "model_data", ROOT / "full_artifact")
    assert result["passed"] is True, result["errors"][:5]
    assert result["inventory_tensors"] == 340
    assert result["artifact_tensors"] == 340
    assert result["checked_blocks"] > 15000
