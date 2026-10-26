"""Batched passes: B tokens per weight pass on the resident exact card.

A batched card (ResidentWeightTop(batch=B)) fetches each weight word once for B activation
vectors: every beat into the core carries B activations, every rail word of a lane holds B
accumulators, and Stage B walks the rails once per token. The driver sends the B vectors
token-interleaved, each with its own block-fixed scale, and unpacks the token-major results.
Every row of every token must equal the golden model exactly -- the same card, one token at
a time -- and a pass must cost B tokens far fewer cycles than B unbatched passes.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

pytest.importorskip("amaranth")

from hardware.rtl.cosim import RtlSimBridge  # noqa: E402
from railnet.runtime.pcie import RailNetPCIeDriver  # noqa: E402
from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden  # noqa: E402

CARD = dict(
    num_tiles=4,
    rails=16,
    datapath="bf16w",
    lanes=3,
    codebook_depth=64,
    codebook_banks=1,
    codebook_share=2,
    rail_share=True,
    resident_words=4096,
    x_depth=128,
    prog_words=512,
    weight_port="external",
    prog_port="external",
    route_w=8,
    dram_latency=12,
    dram_interval=1,
)


def _layers(rng):
    a = bf16_tensor(rng, 10, 48, rails=16, routes=40, max_terms=3)
    a.route_ids = np.minimum(rng.geometric(0.12, a.route_ids.shape) - 1, 39)
    b = bf16_tensor(rng, 7, 32, rails=16, routes=30, max_terms=3)
    return a, b


def _x(rng, n, in_f):
    # each token with its own range: the driver gives every token its own block-fixed scale
    return rng.standard_normal((n, in_f)) * 2.0 ** rng.integers(-8, 4, (n, 1))


def _dispatch(bridge, layers, batches):
    drv = RailNetPCIeDriver(bridge=bridge)
    for ct in layers:
        drv.load_resident(ct)
    out, cycles = [], []
    for ct, x in batches:
        c0 = bridge.cycles
        out.append(drv.dispatch_linear(x, ct))
        cycles.append(bridge.cycles - c0)
    return out, cycles


@pytest.mark.parametrize(
    "batch,extra",
    [
        (2, {}),
        (3, {"overlap": True, "term_reg": True, "rmw_reg": True}),
        (4, {"overlap": True, "route_code_short": 3, "route_code_groups": 2, "term_reg": True}),
        # the results out of the tile array several a beat, token by token
        (2, {"overlap": True, "result_words": 8}),
        (3, {"overlap": True, "result_words": 2}),
    ],
)
def test_batched_card_equals_the_golden_model_for_every_token(batch, extra):
    rng = np.random.default_rng(90 + batch)
    a, b = _layers(rng)
    # a full batch, a short one (padded with zeros on the card), and more tokens than one
    # batch holds (two passes of the same layer)
    batches = [(a, _x(rng, batch, 48)), (b, _x(rng, batch - 1, 32)), (a, _x(rng, batch + 1, 48))]
    bridge = RtlSimBridge(batch=batch, **CARD, **extra)
    try:
        assert bridge.hw_caps["batch"] == batch
        ys, _ = _dispatch(bridge, (a, b), batches)
        assert RailNetPCIeDriver(bridge=bridge).card_caps()["batch"] == batch
    finally:
        bridge.close()
    for (ct, x), y in zip(batches, ys):
        assert y.shape == (x.shape[0], ct.out_features)
        for r in range(x.shape[0]):
            np.testing.assert_array_equal(y[r], golden(ct, x[r], lanes=3))


def test_a_batched_pass_costs_less_than_one_pass_per_token():
    rng = np.random.default_rng(7)
    a, _ = _layers(rng)
    x = _x(rng, 4, 48)
    one = RtlSimBridge(**CARD, overlap=True)
    try:
        y1, c1 = _dispatch(one, (a,), [(a, x)])
    finally:
        one.close()
    four = RtlSimBridge(batch=4, **CARD, overlap=True)
    try:
        y4, c4 = _dispatch(four, (a,), [(a, x)])
    finally:
        four.close()
    np.testing.assert_array_equal(y4[0], y1[0])
    # four tokens, one weight stream: the inputs are fetched and streamed once
    assert c4[0] < 0.6 * c1[0], (c4, c1)


def test_the_driver_refuses_a_batch_the_card_does_not_have():
    bridge = RtlSimBridge(batch=2, **CARD)
    try:
        drv = RailNetPCIeDriver(bridge=bridge, hw_caps={"batch": 3})
        with pytest.raises(ValueError, match="batch"):
            drv.hw_caps()
    finally:
        bridge.close()


@pytest.mark.skipif(shutil.which("verilator") is None, reason="needs verilator")
def test_verilator_runs_the_batched_card_in_the_amaranth_cycles():
    from hardware.rtl.verilator_sim import VerilatorBridge

    rng = np.random.default_rng(12)
    a, b = _layers(rng)
    batches = [(a, _x(rng, 3, 48)), (b, _x(rng, 2, 32))]
    kw = dict(CARD, overlap=True, term_reg=True, route_code_short=3, route_code_groups=2)
    kw.pop("dram_latency"), kw.pop("dram_interval")
    amaranth = RtlSimBridge(batch=3, dram_latency=12, dram_interval=1, **kw)
    try:
        y_am, c_am = _dispatch(amaranth, (a, b), batches)
    finally:
        amaranth.close()
    kw.pop("weight_port"), kw.pop("prog_port")
    verilated = VerilatorBridge(batch=3, dram_latency=12, dram_interval=1, **kw)
    try:
        y_vl, c_vl = _dispatch(verilated, (a, b), batches)
    finally:
        verilated.close()
    for ya, yv in zip(y_am, y_vl):
        np.testing.assert_array_equal(yv, ya)
    assert c_vl == c_am


def test_sequences_decoded_together_on_the_batched_card_top(tmp_path):
    """Three sequences decoded together (railnet/runtime/batched_generation.py) on the batched
    exact card as placed -- the card top behind its clock crossing and DMA byte interface,
    codebook per pair, one rail memory, coded stream, registered terms, overlapped passes,
    three tokens per pass: each sequence gets the tokens Bf16wCardEmulator gives it alone,
    and every linear of a decode step is one pass for all three."""
    from hardware.rtl.cosim import RtlDmaTransport
    from railnet.compiler.model import compile_model
    from railnet.runtime.batched_generation import generate_batch
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_device import ExactCardDevice
    from railnet.runtime.card_dma import CardDmaBridge
    from railnet.runtime.transformer import RailNetModel
    from tests.exactness.test_end_to_end_runtime import _build_model

    src, _ = _build_model(np.random.default_rng(0), tmp_path)
    out = tmp_path / "compiled"
    assert (
        compile_model(
            str(src), out_dir=str(out), rails=256, max_terms=3, max_iters=8, verbose=False
        )["verdict"]
        == "PASS"
    )
    prompts = [[3, 1, 4, 1, 5], [9, 2], [6, 5, 3, 5]]
    alone = []
    for p in prompts:
        m = RailNetModel.load(str(out))
        m.attach_card(Bf16wCardEmulator(str(src)))
        alone.append(m.generate(p, max_new_tokens=3, backend="card")["tokens"])

    rtl = RtlSimBridge(
        card_top=True,
        core_period=1.3e-8,
        num_tiles=4,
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
        overlap=True,
        batch=3,
        resident_words=8192,
        x_depth=64,
        weight_port="external",
        prog_port="external",
        dram_latency=12,
        fifo_depth=32,
    )
    try:
        driver = RailNetPCIeDriver(bridge=CardDmaBridge(RtlDmaTransport(rtl)))  # no hw_caps
        assert driver.hw_caps()["batch"] == 3
        model = RailNetModel.load(str(out))
        device = ExactCardDevice(driver, model)
        model.attach_card(device)
        w0 = rtl.csr_writes
        res = generate_batch(model, prompts, max_new_tokens=3)
        # the prefill step's 11 tokens take 4 passes per linear, each decode step's 3 one
        prefill_rows = sum(len(p) for p in prompts)
        passes = 14 * -(-prefill_rows // 3) + (device.calls - 14)
    finally:
        rtl.close()
    assert [r["tokens"] for r in res["results"]] == alone
    assert res["card_calls"] == device.calls == 14 * 3  # 2 layers x 7 linears x 3 steps
    assert rtl.csr_writes - w0 == 6 * passes  # six register writes per pass


def test_speculative_decoding_on_the_batched_card(tmp_path):
    """One sequence decoded speculatively (railnet/runtime/speculative.py) on the batched
    exact card, four tokens per pass: the last token and three guesses go through each linear
    as one pass, and the tokens are exactly what plain greedy decoding on the card model
    gives."""
    from railnet.compiler.model import compile_model
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_device import ExactCardDevice
    from railnet.runtime.speculative import generate_speculative
    from railnet.runtime.transformer import RailNetModel
    from tests.exactness.test_end_to_end_runtime import _build_model

    src, _ = _build_model(np.random.default_rng(0), tmp_path)
    out = tmp_path / "compiled"
    assert (
        compile_model(
            str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
        )["verdict"]
        == "PASS"
    )
    prompt = [3, 1, 4, 1, 5, 3, 1, 4]
    emulated = RailNetModel.load(str(out))
    emulated.attach_card(Bf16wCardEmulator(str(src)))
    plain = emulated.generate(prompt, max_new_tokens=10, backend="card")["tokens"]

    rtl = RtlSimBridge(
        num_tiles=4,
        datapath="bf16w",
        rails=32,
        lanes=4,
        codebook_banks=1,
        codebook_depth=128,
        route_w=9,
        overlap=True,
        batch=4,
        resident_words=8192,
        x_depth=64,
        prog_words=4096,
    )
    try:
        model = RailNetModel.load(str(out))
        device = ExactCardDevice(RailNetPCIeDriver(bridge=rtl), model)
        model.attach_card(device)
        w0 = rtl.csr_writes
        spec = generate_speculative(model, prompt, max_new_tokens=10, backend="card", draft=3)
    finally:
        rtl.close()
    assert spec["tokens"] == plain
    # the prefill (8 tokens: 2 passes per linear) and one pass per linear per chunk
    assert rtl.csr_writes - w0 == 6 * 14 * (2 + spec["steps"])
    assert spec["steps"] < len(spec["tokens"]) - 1  # some guesses were kept


def test_the_serving_engine_on_the_batched_card_top(tmp_path):
    """railnet serve's engine in front of the batched exact card top (clock crossing, DMA
    byte interface, three tokens per pass): requests greedy and sampled, one arriving while
    the others run, prompts prefilled two tokens a step -- each gets the tokens the card's
    software model gives it alone, and the decode steps share the card's passes."""
    from hardware.rtl.cosim import RtlDmaTransport
    from railnet.compiler.model import compile_model
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_device import ExactCardDevice
    from railnet.runtime.card_dma import CardDmaBridge
    from railnet.runtime.serving import Engine, Request
    from railnet.runtime.transformer import RailNetModel
    from tests.exactness.test_end_to_end_runtime import _build_model

    src, _ = _build_model(np.random.default_rng(0), tmp_path)
    out = tmp_path / "compiled"
    assert (
        compile_model(
            str(src), out_dir=str(out), rails=256, max_terms=3, max_iters=8, verbose=False
        )["verdict"]
        == "PASS"
    )
    cases = [
        ([3, 1, 4, 1, 5], dict(max_tokens=3)),
        ([9, 2], dict(max_tokens=3, temperature=1.2, seed=5)),
        ([6, 5, 3, 5], dict(max_tokens=2, temperature=0.9, top_k=4, seed=8)),
    ]
    alone = []
    for p, kw in cases:
        m = RailNetModel.load(str(out))
        m.attach_card(Bf16wCardEmulator(str(src)))
        sampling = {k: kw[k] for k in ("temperature", "top_k", "seed") if k in kw}
        alone.append(
            m.generate(p, max_new_tokens=kw["max_tokens"], backend="card", **sampling)["tokens"]
        )

    rtl = RtlSimBridge(
        card_top=True,
        core_period=1.3e-8,
        num_tiles=4,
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
        rmw_reg=True,
        batch=3,
        resident_words=8192,
        x_depth=64,
        weight_port="external",
        prog_port="external",
        dram_latency=12,
        fifo_depth=32,
    )
    try:
        driver = RailNetPCIeDriver(bridge=CardDmaBridge(RtlDmaTransport(rtl)))
        model = RailNetModel.load(str(out))
        device = ExactCardDevice(driver, model)
        model.attach_card(device)
        engine = Engine(model, backend="card", max_batch=3, prefill_chunk=2)
        try:
            reqs = [engine.submit(Request(p, **kw)) for p, kw in cases[:2]]
            reqs.append(engine.submit(Request(cases[2][0], **cases[2][1])))
            for r in reqs:
                r.wait(1800)
        finally:
            engine.close()
    finally:
        rtl.close()
    assert [r.tokens for r in reqs] == alone
    assert engine.stats["max_active"] == 3


@pytest.mark.parametrize("batch", [2, 4])
def test_the_wide_activation_port_takes_an_input_a_beat(batch):
    """The card's own producer (the layer sequencer's dispatcher) sends an input's B
    activations in one beat on x_axis, where the host sends B beats: every token's results
    the golden model's, and the stream B times shorter -- the pass no longer waits on it."""
    rng = np.random.default_rng(60 + batch)
    a, b = _layers(rng)
    batches = [(a, _x(rng, batch, 48)), (b, _x(rng, batch, 32))]
    runs = {}
    for wide in (False, True):
        bridge = RtlSimBridge(batch=batch, **CARD, overlap=True, wide_x=wide)
        try:
            ys, cycles = _dispatch(bridge, (a, b), batches)
            runs[wide] = (ys, cycles, bridge.beats_in)
        finally:
            bridge.close()
    for (ct, x), y in zip(batches, runs[True][0]):
        for r in range(x.shape[0]):
            np.testing.assert_array_equal(y[r], golden(ct, x[r], lanes=3))
    assert runs[True][2] * batch == runs[False][2]  # beats: an input's B in one
    assert sum(runs[True][1]) < sum(runs[False][1]), (runs[True][1], runs[False][1])


@pytest.mark.parametrize("batch,result_words", [(2, 1), (3, 2)])
def test_the_top_k_unit_keeps_each_tokens_largest_results(batch, result_words):
    """A batched card's top-k unit: a unit a token, each result beat to its token's
    (the gather's tuser), every token's k largest and their rows -- card_topk of that
    token's results -- back token by token; then the results pass through again."""
    from railnet.runtime.card_lm_head import card_topk

    rng = np.random.default_rng(80 + batch)
    ct = bf16_tensor(rng, 37, 24, rails=16, routes=40, max_terms=3)
    bridge = RtlSimBridge(batch=batch, **CARD, overlap=True, topk=4, result_words=result_words)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        assert drv.hw_caps()["topk"] == 4
        drv.load_resident(ct)
        for seed in range(2):
            x = _x(np.random.default_rng(seed), batch, 24)
            got = drv.dispatch_linear_topk(x, ct)
            assert len(got) == batch
            for t, (ids, vals) in enumerate(got):
                want_ids, want_vals = card_topk(golden(ct, x[t], lanes=3), 4)
                assert ids.tolist() == want_ids.tolist(), (seed, t)
                np.testing.assert_array_equal(vals, want_vals)
        y = drv.dispatch_linear(x, ct)
        for t in range(batch):
            np.testing.assert_array_equal(y[t], golden(ct, x[t], lanes=3))
    finally:
        bridge.close()
