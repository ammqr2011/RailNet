"""The card emulator returns exactly what the RTL card returns, and runs a model.

railnet.runtime.card_emulator.CardEmulator computes a card image's linears the
way the card does (int8 x int16, int32-saturated). It is only trustworthy as a
stand-in for the card if its integers equal the RTL's -- checked here layer by
layer against RtlSimBridge -- and then a whole (synthetic Gemma-style) model
generates through it with RailNetModel(backend="card").
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.rtl.cosim import RtlSimBridge
from railnet.artifacts.card_image import CardImage, pack_card_image
from railnet.runtime.card_emulator import CardEmulator
from railnet.runtime.pcie import RailNetPCIeDriver
from railnet.runtime.transformer import RailNetModel
from tests.exactness.test_end_to_end_runtime import _build_model


@pytest.fixture(scope="module")
def model_and_card(tmp_path_factory):
    root = tmp_path_factory.mktemp("card_emulator")
    src, _tensors = _build_model(np.random.default_rng(0), root)
    card = root / "model.rncard"
    pack_card_image(str(src), str(card), verbose=False)
    return src, card


def test_emulator_integers_equal_the_rtl_card(model_and_card):
    _src, card_path = model_and_card
    img = CardImage(str(card_path))
    emu = CardEmulator(img)
    card = RtlSimBridge(
        num_tiles=4, rails=32, codebook_depth=256, resident_words=2048, x_depth=64, prog_words=4096
    )
    try:
        driver = RailNetPCIeDriver(bridge=card)
        driver.load_card_image(img)
        rng = np.random.default_rng(1)
        for name in img.names:
            layer = img.layer(name)
            x16 = rng.integers(-32768, 32768, layer.in_features)
            rtl = np.rint(driver.dispatch_layer(name, x16) / layer.scale).astype(np.int64)
            np.testing.assert_array_equal(emu.integer_linear(name, x16), rtl, err_msg=name)
    finally:
        card.close()


def test_model_generates_through_the_card_backend(model_and_card):
    src, card_path = model_and_card
    model = RailNetModel.from_source(str(src))
    model.attach_card(str(card_path))
    ids = [3, 1, 4, 1, 5]
    card_logits = model.forward(ids, backend="card")
    dense_logits = model.forward(ids, backend="dense")
    assert np.all(np.isfinite(card_logits))
    cos = float(
        card_logits @ dense_logits / (np.linalg.norm(card_logits) * np.linalg.norm(dense_logits))
    )
    assert cos > 0.99, cos  # INT8 is close to, not equal to, the float model
    a = model.generate(ids, max_new_tokens=4, backend="card")
    b = model.generate(ids, max_new_tokens=4, backend="card")
    assert a["tokens"] == b["tokens"] and 1 <= len(a["tokens"]) <= 4


def test_card_backend_needs_a_card(model_and_card):
    src, _card = model_and_card
    model = RailNetModel.from_source(str(src))
    with pytest.raises(ValueError, match="attach_card"):
        model.forward([1, 2], backend="card")
