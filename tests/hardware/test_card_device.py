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


def test_the_exact_card_as_placed_runs_the_model(tmp_path):
    """The model on the exact card as it is placed and routed (export --exact-card): the
    256-rail / 3-term default compile, 3 lanes, one codebook per pair of tiles, one rail
    memory for every tile, the two-level coded weight stream -- and a driver told nothing,
    which reads the card's
    capability registers. Logits bit-identical to Bf16wCardEmulator and on the exact CPU
    path's BF16 bits, greedy tokens the same, six writes and no reads per linear."""
    from railnet.compiler.model import compile_model
    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_device import ExactCardDevice

    src, _ = _build_model(np.random.default_rng(0), tmp_path)
    out = tmp_path / "compiled"
    assert (
        compile_model(
            str(src), out_dir=str(out), rails=256, max_terms=3, max_iters=8, verbose=False
        )["verdict"]
        == "PASS"
    )
    emulated = RailNetModel.load(str(out))
    emulated.attach_card(Bf16wCardEmulator(str(src)))
    on_card = RailNetModel.load(str(out))
    rtl = RtlSimBridge(
        **dict(
            CARD,
            datapath="bf16w",
            rails=256,
            lanes=3,
            codebook_banks=1,
            codebook_depth=256,
            route_w=9,
            codebook_share=2,
            route_code_short=5,
            rail_share=True,
            term_reg=True,
        )
    )
    try:
        driver = RailNetPCIeDriver(bridge=CardDmaBridge(RtlDmaTransport(rtl)))  # no hw_caps
        device = ExactCardDevice(driver, on_card)
        caps = driver.hw_caps()
        assert (caps["codebook_share"], caps["route_code_short"], caps["rails"]) == (2, 5, 256)
        handles = list(driver._resident.values())
        assert handles and all(h["code_short"] == 5 for h in handles)  # every stream coded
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


def _build_fp16_model(rng, tmp_path):
    """The exactness suite's small Gemma3 model as an F16 checkpoint, with weights that
    are NOT BF16 values: a coarse grid plus fp16-only low bits (2^-11, 2^-12), so a card
    decoding BF16 rails could not hold them exactly."""
    import json
    import struct

    from tests.exactness.test_end_to_end_runtime import CFG

    _src, tensors = _build_model(rng, tmp_path)
    low = np.array([0.0, 2.0**-11, -(2.0**-11), 3 * 2.0**-12])
    f16 = {
        n: (t.astype(np.float64) + rng.choice(low, t.shape)).astype(np.float16)
        for n, t in tensors.items()
    }
    header, blob, offset = {}, bytearray(), 0
    for name, arr in f16.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blob += raw
        offset += len(raw)
    src = tmp_path / "model_f16.safetensors"
    hjson = json.dumps(header).encode()
    with open(src, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(blob)
    (tmp_path / "config.json").write_text(json.dumps(CFG))
    return src, f16


def test_the_exact_card_runs_an_fp16_model(tmp_path):
    """An FP16 checkpoint compiled to fp16 rails runs on the exact-weight card top built
    with fp16_rails=True (card DRAM, two clocks, byte-level interface): logits
    bit-identical to Bf16wCardEmulator reading the F16 weights, on the same BF16 bits as
    the exact CPU rail path, greedy tokens identical. The format bit costs one CSR write,
    at the first layer; a BF16-only card refuses the model."""
    from railnet.compiler.model import compile_model
    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_device import ExactCardDevice

    src, f16 = _build_fp16_model(np.random.default_rng(0), tmp_path)
    q = f16["model.layers.0.mlp.gate_proj.weight"].astype(np.float64)
    assert not np.array_equal(
        q, (fp32_array_to_bf16_bits(q.astype(np.float32)).astype(np.uint32) << 16).view(np.float32)
    ), "the weights must not be BF16 values"
    out = tmp_path / "compiled"
    man = compile_model(
        str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
    )
    assert man["verdict"] == "PASS" and man["dtype"] == "fp16"
    emulated = RailNetModel.load(str(out))
    emulated.attach_card(Bf16wCardEmulator(str(src)))
    on_card = RailNetModel.load(str(out))
    exact_card = dict(
        CARD, datapath="bf16w", lanes=4, codebook_banks=1, codebook_depth=128, route_w=9
    )

    bf16_only = RtlSimBridge(**exact_card)
    try:
        driver = RailNetPCIeDriver(
            bridge=CardDmaBridge(RtlDmaTransport(bf16_only), bf16_only.hw_caps)
        )
        with pytest.raises(ValueError, match="BF16 rails only"):
            ExactCardDevice(driver, RailNetModel.load(str(out)))
    finally:
        bf16_only.close()

    rtl = RtlSimBridge(**exact_card, fp16_rails=True)
    try:
        device = ExactCardDevice(
            RailNetPCIeDriver(bridge=CardDmaBridge(RtlDmaTransport(rtl), rtl.hw_caps)), on_card
        )
        on_card.attach_card(device)
        ids = [3, 1, 4, 1, 5]
        w0, r0 = rtl.csr_writes, rtl.csr_reads
        logits = on_card.forward(ids, backend="card")
        np.testing.assert_array_equal(logits, emulated.forward(ids, backend="card"))
        assert (rtl.csr_writes - w0, rtl.csr_reads - r0) == (6 * device.vectors + 1, 0)
        exact = emulated.forward(ids, backend="rail")
        bits = lambda a: fp32_array_to_bf16_bits(np.asarray(a, dtype=np.float32))  # noqa: E731
        np.testing.assert_array_equal(bits(logits), bits(exact))
        tokens = on_card.generate(ids, max_new_tokens=2, backend="card")["tokens"]
        assert tokens == emulated.generate(ids, max_new_tokens=2, backend="rail")["tokens"]
    finally:
        rtl.close()


def test_railnet_generate_runs_on_a_board(tmp_path, monkeypatch, capsys):
    """``railnet generate <compiled> --litepcie DMA0 DMA1 CSR_CSV``: the board's transport
    (here the exact card's RTL in its place), every linear loaded into card memory, the
    tokens those of the exact CPU path."""
    import json
    import types

    from railnet import cli
    from railnet.compiler.model import compile_model
    from railnet.runtime import litepcie_card

    src, _ = _build_model(np.random.default_rng(0), tmp_path)
    out = tmp_path / "compiled"
    compile_model(str(src), out_dir=str(out), rails=256, max_terms=3, max_iters=8, verbose=False)
    ids = [3, 1, 4, 1, 5]

    class Tok:
        def encode(self, text):
            return types.SimpleNamespace(ids=ids)

        def decode(self, tokens):
            return " ".join(map(str, tokens))

    monkeypatch.setattr(RailNetModel, "get_tokenizer", lambda self: Tok())
    monkeypatch.setattr(RailNetModel, "prefetch_tokenizer", lambda self: None)
    rtl = RtlSimBridge(
        **dict(
            CARD,
            datapath="bf16w",
            rails=256,
            lanes=3,
            codebook_banks=1,
            codebook_depth=256,
            route_w=9,
            codebook_share=2,
            route_code_short=5,
            rail_share=True,
            term_reg=True,
        )
    )
    opened = []

    def open_board(dma0, dma1, csr_csv, **kw):
        opened.append((dma0, dma1, csr_csv))
        return RtlDmaTransport(rtl)

    monkeypatch.setattr(litepcie_card.LitePCIeCardTransport, "open", open_board)
    try:
        args = cli.build_parser().parse_args(
            [
                "generate",
                str(out),
                "--litepcie",
                "/dev/litepcie0",
                "/dev/litepcie1",
                "csr.csv",
                "--prompt",
                "pi",
                "--max-tokens",
                "2",
            ]  # fmt: skip
        )
        args.func(args)
    finally:
        rtl.close()
    got = json.loads(capsys.readouterr().out)
    assert opened == [("/dev/litepcie0", "/dev/litepcie1", "csr.csv")]
    want = RailNetModel.load(str(out)).generate(ids, max_new_tokens=2, backend="rail")
    assert got["tokens"] == want["tokens"] and got["prompt_tokens"] == ids
    assert got["backend"].startswith("exact card over LitePCIe")


def test_the_lm_head_on_the_card_gives_the_hosts_greedy_tokens(tmp_path):
    """The LM head compiled too (compile_model(..., lm_head=True)) and run on the card top
    with a top-k unit: each step's token comes from the card's 8 largest logits and their
    error bound (railnet/runtime/card_lm_head.py) -- the host's greedy tokens, the same as
    with the host's own LM head, the card's top-k values the emulator's."""
    from railnet.compiler.model import compile_model
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_device import ExactCardDevice
    from railnet.runtime.card_lm_head import card_topk

    src, _ = _build_model(np.random.default_rng(0), tmp_path)
    out = tmp_path / "compiled"
    report = compile_model(
        str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False,
        lm_head=True,
    )  # fmt: skip
    assert report["verdict"] == "PASS"
    assert any(e.get("role") == "lm_head" for e in report["tensors"].values())
    host = RailNetModel.load(str(out))
    emu = Bf16wCardEmulator(str(src))
    on_card = RailNetModel.load(str(out))
    rtl = RtlSimBridge(
        **dict(
            CARD, datapath="bf16w", lanes=4, codebook_banks=1, codebook_depth=128, route_w=9,
            topk=8,
        )
    )  # fmt: skip
    try:
        device = ExactCardDevice(
            RailNetPCIeDriver(bridge=CardDmaBridge(RtlDmaTransport(rtl), rtl.hw_caps)), on_card
        )
        assert device.topk == 8 and device._head is not None
        on_card.attach_card(device, lm_head=True)
        host.attach_card(emu)
        ids = [3, 1, 4, 1, 5]
        got = on_card.generate(ids, max_new_tokens=3, backend="card")["tokens"]
        assert got == host.generate(ids, max_new_tokens=3, backend="card")["tokens"]
        stats = on_card._card_head.stats
        assert stats["calls"] >= 3 and stats["certified"] >= 1, stats
        hn = np.random.default_rng(1).standard_normal(host.ctx.hidden)
        c_ids, c_vals = device.lm_head_topk(device.lm_head_name, hn, 8)
        e_ids, e_vals = card_topk(emu.linear(device.lm_head_name, hn)[0], 8)
        assert c_ids[0].tolist() == e_ids.tolist()
        np.testing.assert_array_equal(c_vals[0], e_vals)
    finally:
        rtl.close()
