"""A transformer generates with every linear on the card RTL, through the whole stack.

model (RailNetModel) -> CardDevice -> RailNetPCIeDriver -> CardDmaBridge (the card's
bytes, railnet/runtime/card_dma.py) -> RtlDmaTransport -> RailNetCardTop in simulation,
with a 100 MHz host clock, an unrelated core clock, and weights plus every layer's rails
and codebook in card DRAM. The card returns the CardEmulator's integers, and the host
side is shared, so logits must be bit-identical to the emulator's and the generated
tokens the same -- the emulator is what ran Gemma3 1B (CLM-31).
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge
from railnet.artifacts.card_image import CardImage, pack_card_image
from railnet.runtime.card_device import CardDevice
from railnet.runtime.card_dma import CardDmaBridge
from railnet.runtime.card_emulator import CardEmulator
from railnet.runtime.pcie import RailNetPCIeDriver
from railnet.runtime.transformer import RailNetModel
from tests.exactness.test_end_to_end_runtime import _build_model

CARD = dict(
    card_top=True,
    core_period=1.3e-8,
    num_tiles=4,
    rails=32,
    codebook_depth=256,
    resident_words=8192,
    x_depth=64,
    route_w=8,
    weight_port="external",
    prog_port="external",
    dram_latency=12,
    fifo_depth=32,
)


@pytest.fixture(scope="module")
def model_and_image(tmp_path_factory):
    root = tmp_path_factory.mktemp("card_device")
    src, _tensors = _build_model(np.random.default_rng(0), root)
    image = root / "model.rncard"
    pack_card_image(str(src), str(image), verbose=False)
    return src, image


def _device(image):
    rtl = RtlSimBridge(**CARD)
    driver = RailNetPCIeDriver(bridge=CardDmaBridge(RtlDmaTransport(rtl), rtl.hw_caps))
    return rtl, CardDevice(driver, image)


def test_the_model_runs_bit_identically_on_the_card_rtl(model_and_image):
    src, image = model_and_image
    emulated = RailNetModel.from_source(str(src))
    emulated.attach_card(CardEmulator(CardImage(str(image))))
    on_card = RailNetModel.from_source(str(src))
    rtl, device = _device(image)
    try:
        on_card.attach_card(device)
        ids = [3, 1, 4, 1, 5]
        w0, r0 = rtl.csr_writes, rtl.csr_reads
        np.testing.assert_array_equal(
            on_card.forward(ids, backend="card"), emulated.forward(ids, backend="card")
        )
        assert device.vectors == len(ids) * len(
            device.names
        )  # every linear, every token, on the card
        assert (rtl.csr_writes - w0, rtl.csr_reads - r0) == (6 * device.vectors, 0)

        a = on_card.generate(ids, max_new_tokens=3, backend="card")
        b = emulated.generate(ids, max_new_tokens=3, backend="card")
        assert a["tokens"] == b["tokens"] and len(a["tokens"]) >= 1
    finally:
        rtl.close()


def test_a_layer_missing_from_the_image_is_refused(model_and_image):
    _src, image = model_and_image
    rtl, device = _device(image)
    try:
        with pytest.raises(KeyError):
            device.linear("model.layers.9.mlp.up_proj.weight", np.ones(8))
    finally:
        rtl.close()


def test_the_exact_card_runs_the_compiled_model_bit_identically(tmp_path):
    """The lossless compile's own BF16 rails and routes on the BF16-weight card top (card
    DRAM, two clocks, byte-level interface): logits bit-identical to Bf16wCardEmulator and on
    the same BF16 bits as the exact CPU rail path, greedy tokens identical to both. The
    compiler pads this model's 32-rail palettes with +0 / -0 rails -- which the card used to
    reject as out of its exponent range."""
    from railnet.compiler.model import compile_model
    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_device import ExactCardDevice

    src, _ = _build_model(np.random.default_rng(0), tmp_path)
    out = tmp_path / "compiled"
    assert (
        compile_model(
            str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
        )["verdict"]
        == "PASS"
    )
    emulated = RailNetModel.load(str(out))
    emulated.attach_card(Bf16wCardEmulator(str(src)))
    on_card = RailNetModel.load(str(out))
    rtl = RtlSimBridge(
        **dict(CARD, datapath="bf16w", lanes=4, codebook_banks=1, codebook_depth=128, route_w=9)
    )
    try:
        device = ExactCardDevice(
            RailNetPCIeDriver(bridge=CardDmaBridge(RtlDmaTransport(rtl), rtl.hw_caps)), on_card
        )
        on_card.attach_card(device)
        ids = [3, 1, 4, 1, 5]
        w0, r0 = rtl.csr_writes, rtl.csr_reads
        logits = on_card.forward(ids, backend="card")
        np.testing.assert_array_equal(logits, emulated.forward(ids, backend="card"))
        assert (rtl.csr_writes - w0, rtl.csr_reads - r0) == (6 * device.vectors, 0)
        exact = emulated.forward(ids, backend="rail")
        bits = lambda a: fp32_array_to_bf16_bits(np.asarray(a, dtype=np.float32))  # noqa: E731
        np.testing.assert_array_equal(bits(logits), bits(exact))
        tokens = on_card.generate(ids, max_new_tokens=2, backend="card")["tokens"]
        assert tokens == emulated.generate(ids, max_new_tokens=2, backend="rail")["tokens"]
    finally:
        rtl.close()
