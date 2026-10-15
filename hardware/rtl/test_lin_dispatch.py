"""hardware/rtl/layer_card.py: LinDispatch replays a linear's register writes in order on its
AXI-Lite master, streams the sequencer's words with an activation of 0 at each bubble
(np.insert positions: at the start, repeated, inside, at the end), tlast on the last beat, and
passes the linear's results back -- with a card side that stalls."""

import numpy as np
from amaranth.sim import Simulator

from hardware.rtl.layer_card import (
    T_BUBBLES,
    T_TAB,
    T_WRITES,
    LinDispatch,
    dispatch_word,
    tab_word,
)


def test_the_dispatcher_replays_the_writes_and_inserts_the_bubbles():
    rng = np.random.default_rng(5)
    linears = [  # (writes, activations, bubbles, rows)
        ([(0x2C, 0x17), (0x50, 3), (0x54, 0x01002020), (0x5C, 1)], 9, [0, 0, 4, 9], 5),
        ([(0x40, 7), (0x5C, 1)], 6, [], 3),
        ([(0x44, 1)], 4, [2, 4, 4], 2),
    ]
    dut = LinDispatch(ldepth=8, ddepth=16, bdepth=16)
    seen_writes, seen_x, sent_res = [], [], []

    async def tb(ctx):
        async def table(sel, entries):
            ctx.set(dut.t_sel, sel)
            for a, v in entries:
                ctx.set(dut.t_we, 1)
                ctx.set(dut.t_addr, a)
                ctx.set(dut.t_data, v)
                await ctx.tick()
            ctx.set(dut.t_we, 0)

        tab, wrs, bub = [], [], []
        for writes, n, bubbles, _rows in linears:
            tab.append(tab_word(len(wrs), len(writes), len(bub), len(bubbles), n + len(bubbles)))
            wrs += [dispatch_word(o, v) for o, v in writes]
            bub += bubbles
        await table(T_TAB, enumerate(tab))
        await table(T_WRITES, enumerate(wrs))
        await table(T_BUBBLES, enumerate(bub))

        for lid, (writes, n, bubbles, rows) in enumerate(linears):
            words = [int(w) for w in rng.integers(1, 1 << 32, n)]
            results = [int(w) for w in rng.integers(0, 1 << 32, rows)]
            got_w, got_x, got_r = [], [], []
            k = 0  # the sequencer's next word
            r = 0  # the card's next result
            n_aw = n_w = n_b = 0  # write addresses, data and responses so far
            cyc = 0
            ctx.set(dut.res_ready, 1)
            while len(got_r) < rows:
                cyc += 1
                assert cyc < 2000
                stall = cyc % 3 == 0  # the card's side is not always ready
                # the sequencer offers its next word
                ctx.set(dut.lin_valid, int(k < n))
                ctx.set(dut.lin_data, words[k] if k < n else 0)
                ctx.set(dut.lin_last, int(k == n - 1))
                ctx.set(dut.lin_id, lid)
                ctx.set(dut.lin_rows, rows)
                ctx.set(dut.awready, int(not stall))
                ctx.set(dut.wready, int(cyc % 4 != 1))
                ctx.set(dut.x_ready, int(not stall))
                streaming = len(got_x) == n + len(bubbles)
                ctx.set(dut.y_valid, int(streaming and r < rows))
                ctx.set(dut.y_data, results[r] if r < rows else 0)
                ctx.set(dut.bvalid, int(n_aw > n_b and n_w > n_b))  # a write both halves in
                # sample before the edge
                aw = ctx.get(dut.awvalid) and ctx.get(dut.awready)
                w = ctx.get(dut.wvalid) and ctx.get(dut.wready)
                if aw:
                    got_w.append(["a", int(ctx.get(dut.awaddr))])
                if w:
                    got_w.append(["d", int(ctx.get(dut.wdata))])
                b = ctx.get(dut.bvalid) and ctx.get(dut.bready)
                if ctx.get(dut.x_valid) and ctx.get(dut.x_ready):
                    got_x.append((int(ctx.get(dut.x_data)), int(ctx.get(dut.x_last))))
                taken = ctx.get(dut.lin_valid) and ctx.get(dut.lin_ready)
                if ctx.get(dut.res_valid) and ctx.get(dut.res_ready):
                    got_r.append(int(ctx.get(dut.res_data)))
                    r += 1
                await ctx.tick()
                n_aw, n_w, n_b = n_aw + int(bool(aw)), n_w + int(bool(w)), n_b + int(bool(b))
                if taken:
                    k += 1
            ctx.set(dut.lin_valid, 0)
            await ctx.tick()
            await ctx.tick()
            assert not ctx.get(dut.busy)
            seen_writes.append(got_w)
            seen_x.append((words, got_x))
            sent_res.append((results, got_r))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for (writes, n, bubbles, rows), got_w, (words, got_x), (results, got_r) in zip(
        linears, seen_writes, seen_x, sent_res, strict=True
    ):
        # the writes, in order: each address and its data
        addr = [v for t, v in got_w if t == "a"]
        data = [v for t, v in got_w if t == "d"]
        pairs = list(zip(addr, data, strict=True))
        assert pairs == [(o, v) for o, v in writes]
        # the stream: np.insert of the bubbles, tlast on the last beat only
        want = np.insert(np.array(words, dtype=np.uint64), bubbles, 0).tolist()
        assert [x for x, _ in got_x] == want
        assert [last for _, last in got_x] == [0] * (len(want) - 1) + [1]
        assert got_r == results
