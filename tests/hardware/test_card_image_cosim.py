"""Card image: safetensors -> INT8 card image file -> card memory -> exact results.

railnet.artifacts.card_image packs every linear of a model as integer rails,
codebook words and a one-byte route index per weight; the driver loads the
file into the resident-weight card (RTL co-simulation) and runs each layer by
name. Results must equal the image's own int8 weights times the int16
activations, exactly, before the per-row dequantization scale.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from hardware.rtl.cosim import RtlSimBridge
from railnet.artifacts.card_image import CardImage, pack_card_image
from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits
from railnet.runtime.pcie import RailNetPCIeDriver

SHAPES = {
    "q_proj": (8, 16),
    "k_proj": (4, 16),
    "v_proj": (4, 16),
    "o_proj": (16, 8),
    "gate_proj": (12, 16),
    "up_proj": (12, 16),
    "down_proj": (16, 12),
}


def _write_safetensors(path, tensors):
    header, blob, offset = {}, bytearray(), 0
    for name, arr in tensors.items():
        bits = fp32_array_to_bf16_bits(arr.astype(np.float32)).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(bits)],
        }
        blob += bits
        offset += len(bits)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        f.write(blob)


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    root = tmp_path_factory.mktemp("card_image")
    rng = np.random.default_rng(3)
    tensors = {}
    for b in range(2):
        for role, shape in SHAPES.items():
            kind = "self_attn" if role.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else "mlp"
            tensors[f"model.layers.{b}.{kind}.{role}.weight"] = rng.normal(0, 0.05, shape)
    st = root / "model.safetensors"
    _write_safetensors(st, tensors)
    out = root / "model.rncard"
    info = pack_card_image(str(st), str(out), verbose=False)
    assert info["tensors"] == 14
    return out, st, tensors


def test_card_image_decodes_to_its_int8_weights(image):
    """rails + codebook + index reproduce per-row int8 quantization exactly."""
    path, _st, tensors = image
    img = CardImage(str(path))
    for name in img.names:
        layer = img.layer(name)
        w = bf16_array_to_float32(fp32_array_to_bf16_bits(tensors[name].astype(np.float32))).astype(
            np.float64
        )
        s = np.max(np.abs(w), axis=1) / 127.0
        want = np.clip(np.round(w / s[:, None]), -128, 127).astype(np.int64)
        np.testing.assert_array_equal(layer.int8_weights(), want, err_msg=name)
        np.testing.assert_allclose(layer.scale, s)


def test_card_image_runs_exactly_on_the_rtl_card(image):
    path, _st, _t = image
    card = RtlSimBridge(
        num_tiles=4, rails=32, codebook_depth=256, resident_words=4096, x_depth=64, prog_words=4096
    )
    try:
        driver = RailNetPCIeDriver(bridge=card)
        names = driver.load_card_image(path)
        img = CardImage(str(path))
        rng = np.random.default_rng(4)
        for name in names:
            layer = img.layer(name)
            x = rng.integers(-300, 301, layer.in_features)
            y = driver.dispatch_layer(name, x)
            exact = layer.int8_weights() @ x
            np.testing.assert_array_equal(np.rint(y / layer.scale), exact, err_msg=name)
    finally:
        card.close()


def test_a_corrupted_card_image_is_refused(image, tmp_path):
    path, _st, _t = image
    bad = tmp_path / "bad.rncard"
    data = bytearray(path.read_bytes())
    data[-5] ^= 0xFF  # inside the last section
    bad.write_bytes(bytes(data))
    with pytest.raises(ValueError):
        CardImage(str(bad))


def test_every_layer_stays_resident_with_programs_in_card_memory(image):
    """An on-chip program memory holds a few layers' rails + codebooks; with
    prog_port="external" they sit in card DRAM next to the weights and the engine
    reads them back through the weight port, so a whole model stays loaded. Every
    layer, in both orders, through a DRAM with latency: exact, 6 writes, 0 reads,
    and every program word fetched from card memory."""
    path, _st, _t = image
    img = CardImage(str(path))
    kw = dict(
        num_tiles=4, rails=32, codebook_depth=256, resident_words=8192, x_depth=64, prog_words=256
    )
    onchip = RtlSimBridge(**kw)
    try:
        with pytest.raises(MemoryError, match="layer program"):
            RailNetPCIeDriver(bridge=onchip).load_card_image(path)
    finally:
        onchip.close()

    card = RtlSimBridge(
        weight_port="external",
        prog_port="external",
        dram_latency=23,
        dram_interval=2,
        fifo_depth=32,
        **kw,
    )
    try:
        driver = RailNetPCIeDriver(bridge=card)
        names = driver.load_card_image(path)
        program = sum(len(h["rails"]) + len(h["entries"]) for h in driver._resident.values())
        assert program > kw["prog_words"]
        rng = np.random.default_rng(5)
        for name in list(names) + list(reversed(names)):
            layer, handle = img.layer(name), driver._resident[name]
            x = rng.integers(-300, 301, layer.in_features)
            w0, r0, d0 = card.csr_writes, card.csr_reads, card.dram_reads
            y = driver.dispatch_layer(name, x)
            np.testing.assert_array_equal(
                np.rint(y / layer.scale), layer.int8_weights() @ x, err_msg=name
            )
            assert (card.csr_writes - w0, card.csr_reads - r0) == (6, 0)
            assert card.dram_reads - d0 == handle["words"] + len(handle["rails"]) + len(
                handle["entries"]
            )
    finally:
        card.close()


def test_programs_in_card_memory_need_a_wide_enough_external_port():
    from hardware.rtl.resident import ResidentWeightTop

    with pytest.raises(ValueError, match="external weight port"):
        ResidentWeightTop(num_tiles=4, prog_port="external")
    with pytest.raises(ValueError, match="must fit a card-memory word"):
        ResidentWeightTop(num_tiles=2, route_w=8, weight_port="external", prog_port="external")
