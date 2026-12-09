"""The two-term codebook layout: two terms a codebook word, third terms in a side table.

RouteDecoderN / RouteDecoderPair with ``side`` = S take the same programming words as the
three-term layout (whole entries) and must decode every route of a layer to the same terms,
as long as the layer's three-term routes are its last entries and number at most S
(the driver's order, railnet/runtime/pcie.py). The base -- where those routes start -- is
learnt from the programming writes, so these tests program layers one after another into
the same codebook bank (a stale base or stale side entries would show), into both banks,
with one, two and four entries a programming write, and layers with no three-term route,
only three-term routes, and empty (bubble) entries.
"""

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.bf16w_tile import RouteDecoderN, RouteDecoderPair, side_entries_ok, term_width

RAILS = 256
TW = term_width(RAILS)


def _entry(terms) -> int:
    w = 0
    for k, (rail, neg) in enumerate(terms):
        w |= (rail | (neg << (TW - 2)) | (1 << (TW - 1))) << (TW * k)
    return w


def _layer(rng, n: int, n3: int, bubbles: int = 0) -> list:
    """n routes: n - n3 of zero to two terms (``bubbles`` of them empty), then n3 of three."""
    routes = []
    for i in range(n):
        if i >= n - n3:
            k = 3
        elif i < bubbles:
            k = 0
        else:
            k = int(rng.integers(1, 3))
        rails = rng.choice(RAILS, k, replace=False)
        routes.append([(int(r), int(rng.integers(0, 2))) for r in rails])
    order = rng.permutation(n - n3 - bubbles) + bubbles  # bubbles anywhere before the block
    head = [routes[i] for i in range(bubbles)] + [routes[i] for i in order]
    head = [head[i] for i in rng.permutation(len(head))]
    return head + routes[n - n3 :]


async def _program(ctx, dut, routes, per: int, bank: int):
    ctx.set(dut.prog_bank, bank)
    for w in range(-(-len(routes) // per)):
        data, mask = 0, 0
        for k in range(per):
            i = w * per + k
            if i < len(routes):
                data |= _entry(routes[i]) << (3 * TW * k)
                mask |= 1 << k
        ctx.set(dut.prog_en, 1)
        ctx.set(dut.prog_addr, w)
        ctx.set(dut.prog_data, data)
        ctx.set(dut.prog_mask, mask)
        await ctx.tick()
    ctx.set(dut.prog_en, 0)


def _terms(ctx, dut, prefix: str = "") -> list:
    out = []
    for k in range(3):
        if ctx.get(getattr(dut, f"{prefix}t{k}_valid")):
            out.append(
                (
                    ctx.get(getattr(dut, f"{prefix}t{k}_rail")),
                    ctx.get(getattr(dut, f"{prefix}t{k}_sign")),
                )
            )
    return out


def _cases(rng, side: int):
    return [
        _layer(rng, 300, side),  # a full side table
        _layer(rng, 40, 0),  # no three-term route: the base is past the layer
        _layer(rng, 200, side // 3, bubbles=3),
        _layer(rng, side, side),  # only three-term routes: the base is 0
        _layer(rng, 517, 17),
    ]


@pytest.mark.parametrize("banks,per", [(1, 1), (2, 1), (1, 2), (2, 4)])
def test_route_decoder_two_term_layout(banks, per):
    side = 64
    rng = np.random.default_rng(banks * 10 + per)
    dut = RouteDecoderN(rails=RAILS, depth=1024, lanes=3, banks=banks, prog_entries=per, side=side)
    layers = _cases(rng, side)
    bad = []

    async def tb(ctx):
        for i, routes in enumerate(layers):
            bank = i % banks
            await _program(ctx, dut, routes, per, bank)
            if banks == 2 and i:
                # the other bank's layer still decodes after this one was programmed
                prev = layers[i - 1]
                ctx.set(dut.active_bank, 1 - bank)
                for r in range(0, len(prev), 7):
                    ctx.set(dut.route_id, r)
                    ctx.set(dut.valid_in, 1)
                    await ctx.tick()
                    if _terms(ctx, dut) != [tuple(t) for t in prev[r]]:
                        bad.append((i - 1, r))
            ctx.set(dut.active_bank, bank)
            for r in rng.permutation(len(routes)):
                ctx.set(dut.route_id, int(r))
                ctx.set(dut.valid_in, 1)
                await ctx.tick()
                if _terms(ctx, dut) != [tuple(t) for t in routes[r]]:
                    bad.append((i, int(r)))
            ctx.set(dut.valid_in, 0)
            await ctx.tick()
            assert not any(ctx.get(getattr(dut, f"t{k}_valid")) for k in range(3))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    assert not bad, bad[:10]


@pytest.mark.parametrize("banks,per", [(1, 1), (2, 2)])
def test_route_decoder_pair_two_term_layout(banks, per):
    side = 64
    rng = np.random.default_rng(100 + banks * 10 + per)
    dut = RouteDecoderPair(
        rails=RAILS, depth=1024, lanes=3, prog_entries=per, banks=banks, side=side
    )
    layers = _cases(rng, side)
    bad = []

    async def tb(ctx):
        for i, routes in enumerate(layers):
            bank = i % banks
            await _program(ctx, dut, routes, per, bank)
            ctx.set(dut.active_bank, bank)
            ra, rb = rng.permutation(len(routes)), rng.permutation(len(routes))
            for a, b in zip(ra, rb, strict=True):
                ctx.set(dut.route_id_a, int(a))
                ctx.set(dut.route_id_b, int(b))
                ctx.set(dut.valid_in_a, 1)
                ctx.set(dut.valid_in_b, int(b) % 5 != 0)  # tile B idles now and then
                await ctx.tick()
                if _terms(ctx, dut, "a_") != [tuple(t) for t in routes[a]]:
                    bad.append(("a", i, int(a)))
                want_b = [tuple(t) for t in routes[b]] if int(b) % 5 else []
                if _terms(ctx, dut, "b_") != want_b:
                    bad.append(("b", i, int(b)))
            ctx.set(dut.valid_in_a, 0)
            ctx.set(dut.valid_in_b, 0)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    assert not bad, bad[:10]


def test_side_table_parameters_are_checked():
    side_entries_ok(64, 1024, 3, 4)
    side_entries_ok(0, 1024, 4)
    for side, lanes, per in ((64, 4, 1), (48, 3, 1), (1024, 3, 1), (2, 3, 4)):
        with pytest.raises(ValueError):
            side_entries_ok(side, 1024, lanes, per)
