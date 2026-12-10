"""BF16-weight card: the PCIe driver runs a layer on RailNetTop(datapath="bf16w") in RTL simulation.

The tiles hold the tensor's own BF16 rails and return the exact dot product of the
weights with the driver's block-fixed-point activations, rounded once to float32
(hardware/rtl/bf16w_tile.py). Every output must equal the golden model
(railnet/runtime/bf16_tile_model.py:exact_tile_row) exactly, through the driver's
real programming, streaming and decoding path.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hardware.rtl.cosim import RtlSimBridge
from railnet.kernel import CompiledTensor, rail_linear
from railnet.runtime.bf16_tile_model import (
    encode_terms,
    exact_tile_row,
    f32_to_bf16_bits,
    term_width,
)
from railnet.runtime.pcie import RailNetPCIeDriver

ROOT = Path(__file__).resolve().parents[2]


def bf16_tensor(rng, out_f, in_f, rails=16, routes=30, max_terms=4, spread=20):
    lens = rng.integers(1, max_terms + 1, routes)
    route_rail = np.concatenate([rng.choice(rails, n, replace=False) for n in lens])
    vals = (
        rng.choice([-1, 1], rails)
        * rng.uniform(1, 2, rails)
        * 2.0 ** rng.integers(-spread, 0, rails)
    ).astype(np.float32)
    return CompiledTensor.from_parts(
        name="cosim_bf16w",
        dtype="bf16",
        rail_count=rails,
        max_terms=max_terms,
        rails=f32_to_bf16_bits(vals),
        route_keys=np.arange(routes),
        route_len=lens,
        route_rail=route_rail.astype(np.uint8),
        route_neg=rng.random(int(lens.sum())) < 0.5,
        route_ids=rng.integers(0, routes, (out_f, in_f)),
        shape=(out_f, in_f),
    )


def golden(ct, x, lanes=4):
    """What the card returns, from the golden model: per row, the exact sum rounded once."""
    q, scale = RailNetPCIeDriver._block_fixed(x, 32)
    bits = f32_to_bf16_bits(np.asarray(ct.rails_f64, dtype=np.float32))
    tw = term_width(ct.rail_count)
    words = []
    for g in range(ct.term_rail.shape[0]):
        terms = [
            (int(ct.term_rail[g, t]), int(ct.term_sign[g, t]))
            for t in np.flatnonzero(ct.term_active[g])
        ]
        words.append(encode_terms(terms, tw))
    base = int(np.maximum((bits.astype(np.int64) >> 7) & 0xFF, 1).min())
    rows = np.asarray(ct.route_ids)
    f32 = (
        np.array(
            [exact_tile_row(q, rows[j], words, bits, lanes=lanes) for j in range(ct.out_features)],
            dtype=np.uint32,
        )
        .view(np.float32)
        .astype(np.float64)
    )
    return f32 * 2.0 ** (base - 134) * scale


def run(ct, x, **bridge_kw):
    bridge = RtlSimBridge(**({"datapath": "bf16w", "lanes": 4} | bridge_kw))
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        y = drv.dispatch_linear(x, ct)
        return y, dict(drv.last_dispatch), bridge.csr_writes
    finally:
        bridge.close()


@pytest.mark.parametrize("weight_stream", [False, True])
def test_bf16w_layer_matches_golden_model_exactly(weight_stream):
    """6 x 40 layer, 16 BF16 rails over 20 binades, 1-4 term routes: two output
    groups, and (route table) several codebook chunks accumulated in Stage A."""
    rng = np.random.default_rng(3 + weight_stream)
    ct = bf16_tensor(rng, 6, 40)
    x = rng.standard_normal(40) * 2.0 ** rng.integers(-8, 4, 40)
    y, info, _ = run(
        ct, x, num_tiles=4, rails=16, codebook_depth=8, route_depth=16, weight_stream=weight_stream
    )
    assert info["output_groups"] == 2
    if not weight_stream:
        assert info["passes"] > info["output_groups"], "the codebook should force several chunks"
    np.testing.assert_array_equal(y, golden(ct, x))
    # ...and it is the product with the real weights, up to the 32-bit activations' rounding.
    ref = rail_linear(x, ct)
    assert np.max(np.abs(y - ref) / (np.abs(ref) + 1e-30)) < 1e-6


def test_bf16w_refuses_rails_the_stage_b_cannot_cover():
    rng = np.random.default_rng(5)
    ct = bf16_tensor(rng, 2, 8, rails=4, routes=4, spread=2)
    ct.rails_f64 = ct.rails_f64.copy()
    ct.rails_f64[0] = 2.0**-80  # 80 binades below the others
    bridge = RtlSimBridge(
        num_tiles=2, rails=16, codebook_depth=8, route_depth=16, datapath="bf16w", lanes=4
    )
    try:
        with pytest.raises(ValueError, match="binades"):
            RailNetPCIeDriver(bridge=bridge).dispatch_linear(np.ones(8), ct)
    finally:
        bridge.close()


def _gemma_checkpoint():
    """The checkpoint compiled/ was built from (its manifest's source_model), else model_data's;
    None when neither is there -- a Git LFS pointer (135 bytes) is not a checkpoint."""
    paths = []
    manifest = ROOT / "compiled" / "manifest.json"
    if manifest.exists():
        src = json.loads(manifest.read_text(encoding="utf-8")).get("source_model")
        if src:
            paths.append(Path(src))
    paths.append(ROOT / "model_data" / "model.safetensors")
    return next((p for p in paths if p.exists() and p.stat().st_size > 1 << 20), None)


def _gemma_slice(rows, cols):
    """``rows`` x ``cols`` of layer-0 q_proj: the first rows, and the first column window
    in which one of their weights needs the artifact's longest route (3 terms at the
    default 256 rails, 4 in a 96-rail compile). The ids go through load_tensor_route_ids --
    the .routeids.npy file is bit-packed."""
    from railnet.artifacts.route_packing import load_tensor_route_ids

    base = ROOT / "compiled" / "layers" / "layer_00"
    if not (base / "q_proj.json").exists():
        pytest.skip("Gemma layer_00 q_proj not present")
    data = json.loads((base / "q_proj.json").read_text(encoding="utf-8"))
    full = load_tensor_route_ids(ROOT / "compiled", "model.layers.0.self_attn.q_proj.weight")[:rows]
    lens = np.array([len(data["routes"][str(k)]) for k in range(len(data["routes"]))])
    longest = int(lens[full].max())
    col = int(np.flatnonzero((lens[full] == longest).any(axis=0))[0])
    c0 = min(max(0, col - cols // 2), full.shape[1] - cols)
    ids = full[:, c0 : c0 + cols]
    model = _gemma_checkpoint()
    if model is not None:  # the ids must reproduce the checkpoint's weights
        from railnet.dtypes.bf16 import bf16_array_to_float32
        from railnet.safetensors_reader import read_tensor_raw

        raw, shape = read_tensor_raw(
            "model.layers.0.self_attn.q_proj.weight", model_file=str(model)
        )
        w = bf16_array_to_float32(raw).reshape(shape)[:rows, c0 : c0 + cols].astype(np.float64)
        rails = bf16_array_to_float32(np.asarray(data["rails"], dtype=np.uint16)).astype(np.float64)
        rec = np.array(
            [
                [sum(s * rails[r] for r, s in data["routes"][str(int(k))]) for k in row]
                for row in ids
            ]
        )
        assert np.array_equal(rec, w)
    keys = sorted(int(k) for k in np.unique(ids))
    remap = {k: i for i, k in enumerate(keys)}
    terms = [data["routes"][str(k)] for k in keys]
    return CompiledTensor.from_parts(
        name="gemma_q_proj_slice",
        dtype="bf16",
        rail_count=data["rail_count"],
        max_terms=longest,
        rails=np.asarray(data["rails"], dtype=np.uint16),
        route_keys=np.arange(len(keys)),
        route_len=np.array([len(t) for t in terms]),
        route_rail=np.array([r for t in terms for r, _ in t], dtype=np.uint8),
        route_neg=np.array([s < 0 for t in terms for _, s in t]),
        route_ids=np.vectorize(remap.get)(ids),
        shape=(rows, cols),
    )


def test_bf16w_real_gemma_slice_every_weight():
    """8 x 128 of layer-0 q_proj -- its real weights as BF16 rails and routes, a route of
    the artifact's longest length included, on tiles with that many lanes: exact against
    the golden model, and within the 32-bit activation rounding of the CPU's exact float64
    product with those weights."""
    ct = _gemma_slice(8, 128)
    lanes = int(ct.max_terms)
    assert int(ct.term_active.sum(axis=1).max()) == lanes
    rng = np.random.default_rng(17)
    x = rng.standard_normal(128) * 2.0 ** rng.integers(-6, 3, 128)
    y, info, writes = run(
        ct,
        x,
        num_tiles=4,
        rails=int(ct.rail_count),
        codebook_depth=128,
        route_depth=128,
        lanes=lanes,
    )
    assert info == {"passes": 2, "output_groups": 2}
    np.testing.assert_array_equal(y, golden(ct, x, lanes=lanes))
    ref = rail_linear(x, ct)
    rel = np.abs(y - ref) / np.abs(ref)
    assert rel.max() < 1e-6, rel.max()


def _run_resident(ct, x, **bridge_kw):
    bridge = RtlSimBridge(**({"datapath": "bf16w", "lanes": 4} | bridge_kw))
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        drv.load_resident(ct)
        w0, r0 = bridge.csr_writes, bridge.csr_reads
        y = drv.dispatch_linear(x, ct)
        return y, dict(drv.last_dispatch), bridge.csr_writes - w0, bridge.csr_reads - r0
    finally:
        bridge.close()


@pytest.mark.parametrize("banks,route_w", [(2, 16), (1, 16), (2, 6)])
def test_bf16w_resident_card_runs_a_layer_from_card_memory(banks, route_w):
    """Weights in card memory, rails + codebook from the on-card engine, every output group
    from the layer sequencer: exact, with the rail exponent base carried by REG_PLAYER_GO;
    also with single-banked codebooks (half the block RAM)."""
    rng = np.random.default_rng(11)
    ct = bf16_tensor(rng, 10, 24)
    x = rng.standard_normal(24) * 2.0 ** rng.integers(-8, 4, 24)
    y, info, writes, reads = _run_resident(
        ct,
        x,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=1024,
        x_depth=64,
        prog_words=256,
        codebook_banks=banks,
        route_w=route_w,
    )
    assert info["sequencer"] and info["output_groups"] == 3
    np.testing.assert_array_equal(y, golden(ct, x))
    # six writes and no reads per layer, as on the INT8 card: the rail exponent range is
    # checked when the layer is loaded, so there is no range_error to poll for
    assert writes == 6 and reads == 0, (writes, reads)


def test_bf16w_resident_card_reads_its_program_from_card_memory():
    """prog_port="external": the 36-bit codebook words and BF16 rails come from card DRAM
    through the weight port (9-bit route ids x 4 tiles = 36-bit words), not an on-chip
    program memory -- still exact, still six writes."""
    rng = np.random.default_rng(11)
    ct = bf16_tensor(rng, 10, 24)
    x = rng.standard_normal(24) * 2.0 ** rng.integers(-8, 4, 24)
    y, info, writes, reads = _run_resident(
        ct,
        x,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=1024,
        x_depth=64,
        codebook_banks=1,
        route_w=9,
        weight_port="external",
        prog_port="external",
        dram_latency=17,
    )
    assert info["sequencer"]
    np.testing.assert_array_equal(y, golden(ct, x))
    assert writes == 6 and reads == 0, (writes, reads)


def test_bf16w_resident_card_real_gemma_slice():
    """8 x 128 of layer-0 gate_proj -- real weights (checked against the checkpoint) as BF16
    rails and routes -- resident on the card: exact against the golden model."""
    ct = _gemma_slice(8, 128)
    lanes = int(ct.max_terms)
    used = int(np.unique(np.asarray(ct.route_ids)).size)
    x = np.random.default_rng(19).standard_normal(128)
    y, info, writes, _ = _run_resident(
        ct,
        x,
        num_tiles=4,
        rails=int(ct.rail_count),
        codebook_depth=1024,
        resident_words=1024,
        x_depth=128,
        prog_words=2048,
        lanes=lanes,
    )
    assert used <= 1024 and info["sequencer"]
    np.testing.assert_array_equal(y, golden(ct, x, lanes=lanes))
    assert writes == 6


@pytest.mark.parametrize("depth", [2, 16])
def test_two_lane_resident_card_equals_the_three_lane_golden_model(depth):
    """acc_lanes=2: two accumulator lanes take routes of up to three terms, a route's third
    term deferred through a FIFO of ``depth`` entries. A third of this tensor's routes have
    three terms, so at depth 2 the driver must place bubbles inside the rows as well as at
    their end (load_resident, railnet/runtime/defer_plan.py): every output is the golden
    model's, still six register writes a layer, and the card flags no overflow."""
    rng = np.random.default_rng(23 + depth)
    ct = bf16_tensor(rng, 10, 40, max_terms=3)
    x = rng.standard_normal(40) * 2.0 ** rng.integers(-8, 4, 40)
    bridge = RtlSimBridge(
        datapath="bf16w",
        lanes=3,
        acc_lanes=2,
        defer_depth=depth,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=1024,
        x_depth=128,
        prog_words=256,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        handle = drv.load_resident(ct)
        assert len(handle["bubbles"]) > 0
        if depth == 2:
            assert (handle["bubbles"] < 40).any()  # some inside the rows
        w0 = bridge.csr_writes
        y = drv.dispatch_linear(x, ct)
        writes = bridge.csr_writes - w0
        assert not drv.read_csr(0x04) & 0x20  # REG_STATUS bit 5: no deferred-term overflow
    finally:
        bridge.close()
    np.testing.assert_array_equal(y, golden(ct, x, lanes=3))
    assert writes == 6


def test_two_lane_resident_card_real_gemma_slice():
    """8 x 128 of layer-0 q_proj, real weights, on a two-lane card with a 16-entry FIFO:
    exact against the three-lane golden model."""
    ct = _gemma_slice(8, 128)
    if int(ct.max_terms) != 3:
        pytest.skip("two-lane tiles take routes of up to three terms")
    x = np.random.default_rng(29).standard_normal(128)
    y, info, writes, _ = _run_resident(
        ct,
        x,
        num_tiles=4,
        rails=int(ct.rail_count),
        codebook_depth=1024,
        resident_words=2048,
        x_depth=192,
        prog_words=2048,
        lanes=3,
        acc_lanes=2,
        defer_depth=16,
    )
    assert info["sequencer"]
    np.testing.assert_array_equal(y, golden(ct, x, lanes=3))
    assert writes == 6


def _three_term_tensor(rng, out_f, in_f, routes=40, n3=12, rails=16):
    """A tensor whose three-term routes are spread through the route ids (the driver must
    move them last for a two-term codebook) and used by most rows."""
    lens = rng.integers(1, 3, routes)
    lens[rng.choice(routes, n3, replace=False)] = 3
    ct = bf16_tensor(rng, out_f, in_f, rails=rails, routes=routes, max_terms=3)
    route_rail = np.concatenate([rng.choice(rails, n, replace=False) for n in lens])
    return CompiledTensor.from_parts(
        name="cosim_two_term",
        dtype="bf16",
        rail_count=rails,
        max_terms=3,
        rails=f32_to_bf16_bits(np.asarray(ct.rails_f64, dtype=np.float32)),
        route_keys=np.arange(routes),
        route_len=lens,
        route_rail=route_rail.astype(np.uint8),
        route_neg=rng.random(int(lens.sum())) < 0.5,
        route_ids=np.asarray(ct.route_ids),
        shape=(out_f, in_f),
    )


@pytest.mark.parametrize(
    "share,acc_lanes,per,banks,code",
    [(1, None, 1, 1, 0), (2, None, 1, 2, 0), (2, 2, 2, 1, 0), (2, None, 2, 1, 4)],
)
def test_two_term_codebook_card_is_exact(share, acc_lanes, per, banks, code):
    """cb_side = 16: two terms a codebook word, the third terms of the layer's three-term
    routes in a side table. The driver puts the layer's 12 three-term routes in a block at
    the end of the codebook -- with a coded stream, those among its most frequent in a
    block at the start (they keep their short addresses) -- each block whole program words,
    and the decoders learn where the blocks are from the programming writes: every output
    is the three-lane golden model's. Two layers back to back, so the second's codebook is
    programmed over the first's."""
    rng = np.random.default_rng(41 + share + per)
    cts = [_three_term_tensor(rng, 10, 40), _three_term_tensor(rng, 6, 40, routes=24, n3=5)]
    xs = [rng.standard_normal(40) * 2.0 ** rng.integers(-8, 4, 40) for _ in cts]
    bridge = RtlSimBridge(
        datapath="bf16w",
        lanes=3,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=2048,
        x_depth=128,
        prog_words=512,
        codebook_share=share,
        rail_share=per > 1,
        prog_entries=per,
        codebook_banks=banks,
        route_code_short=code,
        cb_side=16,
        **({"acc_lanes": acc_lanes, "defer_depth": 8} if acc_lanes else {}),
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        assert drv.hw_caps()["cb_side"] == 16
        handles = [drv.load_resident(ct) for ct in cts]
        for h, ct in zip(handles, cts, strict=True):
            n3 = int((np.asarray(ct.term_active).sum(axis=1) >= 3)[np.unique(ct.route_ids)].sum())
            # three-term entries only in a block at the start and one at the end, each
            # whole program words of ``per`` entries
            has3 = "".join("3" if e >> (2 * 9) else "." for e in h["entries"])
            start = len(has3) - len(has3.lstrip("3"))
            end = len(has3) - len(has3.rstrip("3"))
            assert "3" not in has3[start : len(has3) - end], has3
            assert start % per == 0 and end % per == 0 and start + end >= n3
            if code:
                assert start > 0  # the frequent ones keep their short addresses
            else:
                assert start == 0
        ys = [drv.dispatch_linear(x, ct) for x, ct in zip(xs, cts, strict=True)]
        ys.append(drv.dispatch_linear(xs[0], cts[0]))  # the first layer again, reprogrammed
    finally:
        bridge.close()
    for y, x, ct in zip(ys, xs + xs[:1], cts + cts[:1], strict=True):
        np.testing.assert_array_equal(y, golden(ct, x, lanes=3))


def test_two_term_codebook_refuses_a_layer_with_too_many_three_term_routes():
    rng = np.random.default_rng(5)
    ct = _three_term_tensor(rng, 4, 40, n3=20)
    bridge = RtlSimBridge(
        datapath="bf16w",
        lanes=3,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=1024,
        x_depth=128,
        prog_words=256,
        cb_side=16,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        with pytest.raises(ValueError, match="side table holds 16"):
            drv.load_resident(ct)
    finally:
        bridge.close()


def test_two_term_codebook_card_real_gemma_slice():
    """8 x 128 of layer-0 gate_proj, real weights, on a card with two-term codebook words
    and a 256-entry side table: exact against the three-lane golden model."""
    ct = _gemma_slice(8, 128)
    if int(ct.max_terms) != 3:
        pytest.skip("the two-term layout takes routes of up to three terms")
    three = (np.asarray(ct.term_active).sum(axis=1) >= 3)[np.unique(ct.route_ids)]
    x = np.random.default_rng(31).standard_normal(128)
    y, info, writes, _ = _run_resident(
        ct,
        x,
        num_tiles=4,
        rails=int(ct.rail_count),
        codebook_depth=1024,
        resident_words=1024,
        x_depth=128,
        prog_words=2048,
        lanes=3,
        codebook_share=2,
        cb_side=256,
    )
    assert info["sequencer"] and 0 < int(three.sum()) <= 256
    np.testing.assert_array_equal(y, golden(ct, x, lanes=3))
    assert writes == 6


@pytest.mark.parametrize("rmw_reg,overlap", [(False, False), (True, False), (False, True)])
def test_split_accumulator_card_is_exact(rmw_reg, overlap):
    """acc_split = 32: every lane keeps each rail's sum as its low 32 bits (written every term)
    and its high 12 (written only when the low add carries or borrows, a stage later;
    hardware/rtl/bf16w_tile.py StageALaneBatched split_low). Full-range activations carry
    often; two layers and the first again: every output the golden model's."""
    rng = np.random.default_rng(53 + rmw_reg + 2 * overlap)
    cts = [bf16_tensor(rng, 10, 40, max_terms=3), bf16_tensor(rng, 6, 24, max_terms=3)]
    xs = [
        rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-8, 4, ct.in_features)
        for ct in cts
    ]
    bridge = RtlSimBridge(
        datapath="bf16w",
        lanes=3,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=2048,
        x_depth=128,
        prog_words=512,
        rmw_reg=rmw_reg,
        overlap=overlap,
        acc_split=32,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        for ct in cts:
            drv.load_resident(ct)
        ys = [drv.dispatch_linear(x, ct) for x, ct in zip(xs, cts, strict=True)]
        ys.append(drv.dispatch_linear(xs[0], cts[0]))
    finally:
        bridge.close()
    for y, x, ct in zip(ys, xs + xs[:1], cts + cts[:1], strict=True):
        np.testing.assert_array_equal(y, golden(ct, x, lanes=3))


def test_split_accumulator_card_real_gemma_slice():
    """8 x 128 of layer-0 q_proj, real weights, on a card with split accumulators and a
    two-term codebook: exact against the golden model."""
    ct = _gemma_slice(8, 128)
    if int(ct.max_terms) != 3:
        pytest.skip("three-term routes expected")
    x = np.random.default_rng(37).standard_normal(128)
    y, info, writes, _ = _run_resident(
        ct,
        x,
        num_tiles=4,
        rails=int(ct.rail_count),
        codebook_depth=1024,
        resident_words=1024,
        x_depth=128,
        prog_words=2048,
        lanes=3,
        codebook_share=2,
        cb_side=256,
        rmw_reg=True,
        acc_split=32,
    )
    assert info["sequencer"]
    np.testing.assert_array_equal(y, golden(ct, x, lanes=3))
    assert writes == 6


@pytest.mark.parametrize("result_words", [1, 8])
def test_the_top_k_unit_returns_the_layers_largest_results(result_words):
    """REG_TOPK: a resident layer's results go into the card's top-k unit, which returns
    the k largest and their rows -- card_topk of what dispatch_linear returns, value for
    value -- for one layer, after which results pass through again; fewer rows than k
    come back as just those rows. ``result_words`` 8: the tiles' results leave eight a beat
    (here a beat of four tiles), the unit's eight lanes merge at the end, and the host still
    reads a word a beat."""
    from railnet.runtime.card_lm_head import card_topk

    rng = np.random.default_rng(23)
    ct = bf16_tensor(rng, 37, 24)
    small = bf16_tensor(rng, 5, 24)
    bridge = RtlSimBridge(
        datapath="bf16w",
        lanes=4,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=2048,
        x_depth=64,
        prog_words=512,
        topk=8,
        result_words=result_words,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        assert drv.hw_caps()["topk"] == 8
        drv.load_resident(ct)
        drv.load_resident(small)
        for seed in range(3):
            x = np.random.default_rng(seed).standard_normal(24) * 2.0 ** (4 * seed - 4)
            full = drv.dispatch_linear(x, ct)
            np.testing.assert_array_equal(full, golden(ct, x))
            ids, vals = drv.dispatch_linear_topk(x, ct)
            want_ids, want_vals = card_topk(full, 8)
            assert ids.tolist() == want_ids.tolist()
            np.testing.assert_array_equal(vals, want_vals)
        np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x))
        ids, vals = drv.dispatch_linear_topk(x, small)
        want_ids, want_vals = card_topk(golden(small, x), 8)
        assert len(ids) == 5 and ids.tolist() == want_ids.tolist()
        np.testing.assert_array_equal(vals, want_vals)
    finally:
        bridge.close()
