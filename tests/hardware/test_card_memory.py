"""One card-memory port for the weight fetch and the KV cache (hardware/rtl/card_mem.py).

``CardMemory`` puts the weight fetch's reads, the layer sequencer's KV writes and the
attention's key and value reads on one memory port. Against a memory that takes a request
when it is ready (at random) and answers reads in order after a latency, every client must
get its own answers, in its own order, with what was written last -- a key the KV write put
there a cycle before the attention asks for it included -- whatever the interleaving, for
memory words of one 512-bit unit (eight words a beat) up to a whole beat.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")

from amaranth import Module
from amaranth.lib import wiring
from amaranth.sim import Simulator

from hardware.rtl.card_mem import UNIT, CardMemory
from hardware.rtl.layer_unit import AttnHead


def memory_model(cm, latency, ready_p, rng, weights, log, got, v32):
    """The memory behind ``cm.m_*``: a request taken with probability ``ready_p`` and done
    then, in order (a write's units by its mask; a read's data captured), each read's answer
    ``latency`` cycles later. ``weights`` holds the weight words; ``log`` gets each taken
    request, ``got`` the answers ``cm`` hands its clients."""
    U = cm.units  # noqa: N806
    mem: dict[int, int] = dict(weights)
    unit_mask = (1 << UNIT) - 1

    async def run(ctx):
        """Everything at the clock edge (``sample``): the clients are testbenches too, and
        set their requests in the same cycle as this one sets ``m_req_ready``."""
        cycle, due = 0, []
        outs = (cm.m_req_valid, cm.m_req_addr, cm.m_req_we, cm.m_req_data, cm.m_req_mask,
                cm.w_resp_valid, cm.w_resp_data, cm.k_rsp_valid, cm.k_rsp_data,
                cm.v_rsp_valid, cm.v_rsp_data, *([cm.v_rsp_base] if v32 else []))  # fmt: skip
        while True:
            ready = int(rng.random() < ready_p)
            ctx.set(cm.m_req_ready, ready)
            now = bool(due) and due[0][0] <= cycle
            ctx.set(cm.m_rsp_valid, int(now))
            if now:
                ctx.set(cm.m_rsp_data, due.pop(0)[1])
            (
                _,
                _,
                valid,
                addr,
                we,
                data,
                mask,
                wv,
                wd,
                kv,
                kd,
                vv,
                vd,
                *vb,
            ) = await ctx.tick().sample(*outs)
            if ready and valid:
                if we:
                    word = mem.get(addr, 0)
                    for j in range(U):
                        if mask >> j & 1:
                            sh = UNIT * j
                            word = word & ~(unit_mask << sh) | (data >> sh & unit_mask) << sh
                    mem[addr] = word
                    log.append(("w", addr))
                else:
                    word = mem.get(addr)
                    if word is None:  # never written: noise
                        word = int.from_bytes(rng.bytes(cm.word_w // 8), "little")
                    due.append((cycle + latency, word))
                    log.append(("r", addr))
            if wv:
                got["w"].append(wd)
            if kv:
                got["k"].append(kd)
            if vv:
                got["v"].append((vd, vb[0] if v32 else 0))
            cycle += 1

    return run


def _chunk(rng):
    return int.from_bytes(rng.bytes(UNIT // 8), "little")


@pytest.mark.parametrize(
    "lanes,word_units,v32,latency,ready_p,seed,kv_first",
    [
        (4, 4, False, 1, 1.0, 1, False),  # a beat a word, a memory that answers next cycle
        (4, 1, False, 12, 0.7, 2, False),  # four words a beat, latency, refusals
        (8, 2, True, 25, 0.5, 3, False),  # values in 32 bits with their key's base, slow
        (2, 2, False, 3, 0.9, 4, False),
        (4, 1, False, 12, 0.7, 5, True),  # the attention's words first
    ],
)
def test_every_client_gets_its_own_answers_in_order(lanes, word_units, v32, latency, ready_p,
                                                    seed, kv_first):  # fmt: skip
    """Random KV writes, key and value beats asked for and weight words read, all at once
    and at random: every key beat is the chunk of its D keys last written, every value beat
    its key's D column groups (and, v32, the key's base), every weight word the one at its
    address, each client's in the order it asked; a beat asked for right after its last
    write sees that write."""
    rng = np.random.default_rng(seed)
    attn = AttnHead(64, n_max=12, slots=3, heads=1, lanes=lanes, v32=v32, kv_port=True)
    cm = CardMemory(attn, weight_w=40, word_w=UNIT * word_units, kv_base=4096, outstanding=16,
                    kv_first=kv_first)  # fmt: skip
    D, ch = lanes, attn.chunks  # noqa: N806
    weights = {a: int(rng.integers(0, 1 << 40)) for a in range(64)}
    keys: dict = {}  # (slot, key, chunk) -> bits, as written so far
    values: dict = {}  # (slot, key, chunk) -> (bits, base)
    log: list = []
    got = {"k": [], "v": [], "w": []}
    want = {"k": [], "v": [], "w": []}
    done: list = []
    v_lane = 256 if v32 else UNIT

    async def writes_and_reads(ctx):
        """Writes keys' and values' chunks at random; after each, asks for the beat that holds
        it and waits for the answer before the next write (so the beat's want is fixed)."""
        for step in range(70):
            slot, key = int(rng.integers(0, 3)), int(rng.integers(0, 12))
            c, value = int(rng.integers(0, ch)), bool(rng.random() < 0.5)
            bits = _chunk(rng)
            base = int(rng.integers(-2000, 2000))
            ctx.set(cm.kv_wr_valid, 1)
            ctx.set(cm.kv_wr_value, int(value))
            ctx.set(cm.kv_wr_slot, slot)
            ctx.set(cm.kv_wr_key, key)
            ctx.set(cm.kv_wr_chunk, c)
            ctx.set(cm.kv_wr_data, bits)
            if v32:
                ctx.set(cm.kv_wr_base, base)
            await ctx.tick().until(cm.kv_wr_ready)
            ctx.set(cm.kv_wr_valid, 0)
            if value:  # the beat of the key's D groups that holds the chunk
                values[(slot, key, c)] = (bits, base)
                g0 = c // D * D
                want["v"].append([values.get((slot, key, g0 + u)) for u in range(D)])
                ctx.set(cm.v_req_slot, slot)
                ctx.set(cm.v_req_key, key)
                ctx.set(cm.v_req_group, g0)
                ctx.set(cm.v_req_valid, 1)
                await ctx.tick().until(cm.v_req_ready)
                ctx.set(cm.v_req_valid, 0)
            else:  # the beat of D keys that holds it
                keys[(slot, key, c)] = bits
                k0 = key // D * D
                want["k"].append([keys.get((slot, k0 + u, c)) for u in range(D)])
                ctx.set(cm.k_req_slot, slot)
                ctx.set(cm.k_req_key, k0)
                ctx.set(cm.k_req_chunk, c)
                ctx.set(cm.k_req_valid, 1)
                await ctx.tick().until(cm.k_req_ready)
                ctx.set(cm.k_req_valid, 0)
            while len(got["k"]) < len(want["k"]) or len(got["v"]) < len(want["v"]):
                await ctx.tick()
            if step % 7 == 0:
                for _ in range(int(rng.integers(0, 4))):
                    await ctx.tick()
        done.append(1)

    async def weight_reads(ctx):
        for _ in range(60):  # weight words read all along
            a = int(rng.integers(0, 64))
            ctx.set(cm.w_req_addr, a)
            ctx.set(cm.w_req_valid, 1)
            await ctx.tick().until(cm.w_req_ready)
            ctx.set(cm.w_req_valid, 0)
            want["w"].append(weights[a])
            for _ in range(int(rng.integers(0, 3))):
                await ctx.tick()

    m = Module()
    m.submodules.cm = cm
    sim = Simulator(m)
    sim.add_clock(1e-6)
    sim.add_testbench(
        memory_model(cm, latency, ready_p, rng, weights, log, got, v32), background=True
    )
    sim.add_testbench(weight_reads)
    sim.add_testbench(writes_and_reads)
    sim.run_until(2e-2)
    assert done, "the writes and reads did not finish"

    assert got["w"] == want["w"]
    assert len(got["k"]) == len(want["k"]) and len(got["v"]) == len(want["v"])
    for beat, lanes_want in zip(got["k"], want["k"], strict=True):
        for u, w in enumerate(lanes_want):
            if w is not None:  # a key never written: whatever the memory held
                assert beat >> (UNIT * u) & ((1 << UNIT) - 1) == w
    for (beat, base), lanes_want in zip(got["v"], want["v"], strict=True):
        if v32 and lanes_want[0] is not None:
            assert base == lanes_want[0][1]
        for u, w in enumerate(lanes_want):
            if w is not None:
                assert beat >> (v_lane * u) & ((1 << v_lane) - 1) == w[0] & ((1 << v_lane) - 1)
    # the port was shared: the clients' requests interleave
    kinds = [k for k, _ in log]
    assert "w" in kinds and "r" in kinds
    first_kv = min(i for i, (k, a) in enumerate(log) if a >= 4096)
    assert any(a < 4096 for _, a in log[first_kv:]), "the weight reads ran apart from the KV"


def test_the_layout_keeps_a_beat_in_consecutive_words():
    """A key beat's D keys, and a value beat's D groups, are consecutive units, aligned to
    the beat: D / U words in a row, whatever the slot, chunk or key."""
    attn = AttnHead(256, n_max=40, slots=4, heads=4, lanes=8, kv_port=True)
    cm = CardMemory(attn, word_w=UNIT * 2)
    for slot in range(4):
        for c in range(attn.chunks):
            for key in range(0, 40 + attn.step, 8):
                u0 = cm.key_unit(slot, key, c)
                assert u0 % 8 == 0
                assert [cm.key_unit(slot, key + u, c) for u in range(8)] == list(range(u0, u0 + 8))
            for g in range(0, attn.groups, 8):
                u0 = cm.value_unit(slot, 5, g)
                assert u0 % 8 == 0 and cm.value_unit(slot, 5, g + 7) == u0 + 7
    keys = {cm.key_unit(s, k, c) for s in range(4) for c in range(attn.chunks)
            for k in range(40 + attn.step)}  # fmt: skip
    vals = {cm.value_unit(s, k, g) for s in range(4) for k in range(40) for g in range(attn.groups)}
    assert not keys & vals  # no key and value share a unit


def test_the_card_memory_rejects_words_it_cannot_split_a_beat_into():
    attn = AttnHead(64, n_max=8, lanes=2, kv_port=True)
    with pytest.raises(ValueError, match="512 times a power of two"):
        CardMemory(attn, word_w=UNIT * 4)  # wider than a beat
    with pytest.raises(ValueError, match="512 times a power of two"):
        CardMemory(attn, word_w=768)
    with pytest.raises(ValueError, match="weight word"):
        CardMemory(attn, weight_w=2048, word_w=UNIT)


def _bits_word(vals):
    return sum(
        int(b) << (64 * j) for j, b in enumerate(np.asarray(vals, np.float64).view(np.uint64))
    )


@pytest.mark.parametrize(
    "lanes,window,word_units,n_max,seed", [(2, 5, 1, 96, 11), (4, 13, 2, 144, 12)]
)
def test_a_local_layers_ring_holds_its_window_at_any_context(lanes, window, word_units, n_max,
                                                             seed):  # fmt: skip
    """A local layer's cache in a ring (``windows``): keys written one by one far past the
    ring's length -- each new one in the place of one no run reads any more -- and, at
    several lengths, a trimmed attention run (AttnHead(kv_port, trim)) over the window
    through CardMemory: every head the host's attend() over the whole history, bit for
    bit; the ring a fraction of the cache a global layer keeps."""
    from research.attn_overlap_cycles import host_attend

    from hardware.rtl.layer_unit import LANES

    rng = np.random.default_rng(seed)
    d, heads = 64, 2
    attn = AttnHead(d, n_max=n_max, slots=2, heads=heads, lanes=lanes, kv_port=True)
    cm = CardMemory(attn, word_w=UNIT * word_units, kv_base=0, windows=[window, None])
    ring = cm.rings[0]
    assert ring is not None and 2 * ring + 7 <= n_max and cm.rings[1] is None
    assert cm.strides[0] < cm.strides[1]  # the local slot: a ring; the global: every key
    q_scale = float(d**-0.5)
    k = rng.standard_normal((n_max, d)) * 2.0 ** rng.integers(-3, 3, (n_max, 1))
    v = rng.standard_normal((n_max, d)) * 2.0 ** rng.integers(-6, 6, (n_max, d))
    qs = {
        n: rng.standard_normal((heads, d)) * 3.0
        for n in (window + 2, ring + 3, 2 * ring + 7, n_max)
    }
    got: dict = {}
    m = Module()
    m.submodules.attn, m.submodules.cm = attn, cm
    for name in cm.signature.members:
        if name.startswith(("k_req", "k_rsp", "v_req", "v_rsp")):
            if attn.signature.members[name].flow == wiring.Out:
                m.d.comb += getattr(cm, name).eq(getattr(attn, name))
            else:
                m.d.comb += getattr(attn, name).eq(getattr(cm, name))

    async def tb(ctx):
        for t in range(n_max):
            for c in range(attn.chunks):  # the new key and value, into slot 0's ring
                for value, mat in ((0, k), (1, v)):
                    ctx.set(cm.kv_wr_valid, 1)
                    ctx.set(cm.kv_wr_value, value)
                    ctx.set(cm.kv_wr_slot, 0)
                    ctx.set(cm.kv_wr_key, t)
                    ctx.set(cm.kv_wr_chunk, c)
                    ctx.set(cm.kv_wr_data, _bits_word(mat[t, c * LANES : (c + 1) * LANES]))
                    await ctx.tick().until(cm.kv_wr_ready)
            ctx.set(cm.kv_wr_valid, 0)
            n = t + 1
            if n not in qs:
                continue
            for h in range(heads):
                for c in range(attn.chunks):
                    ctx.set(attn.q_we, 1)
                    ctx.set(attn.q_head, h)
                    ctx.set(attn.q_chunk, c)
                    ctx.set(attn.q_data, _bits_word(qs[n][h, c * LANES : (c + 1) * LANES]))
                    await ctx.tick()
            ctx.set(attn.q_we, 0)
            ctx.set(attn.slot, 0)
            ctx.set(attn.n, n)
            ctx.set(attn.lo, max(0, n - window))
            ctx.set(attn.scale, int(np.float64(q_scale).view(np.uint64)))
            ctx.set(attn.start, 1)
            await ctx.tick().until(attn.ready)
            ctx.set(attn.start, 0)
            out = {}
            while True:
                _, _, yv, yg, y, done = await ctx.tick().sample(
                    attn.y_valid, attn.y_group, attn.y, attn.done
                )
                if yv:
                    out[yg] = y
                if done:
                    break
            mask = 2**64 - 1
            got[n] = np.array(
                [[(out[g] >> (64 * (LANES * h + j))) & mask for g in range(attn.chunks)
                  for j in range(LANES)] for h in range(heads)], np.uint64)  # fmt: skip

    sim = Simulator(m)
    sim.add_clock(1e-6)
    sim.add_testbench(memory_model(cm, 9, 0.8, rng, {}, [], {"w": [], "k": [], "v": []}, False),
                      background=True)  # fmt: skip
    sim.add_testbench(tb)
    sim.run()
    assert sorted(got) == sorted(qs)
    for n, q in qs.items():
        want = host_attend(q, k[:n], v[:n], max(0, n - window), q_scale).view(np.uint64)
        for h in range(heads):
            np.testing.assert_array_equal(got[n][h], want[h], err_msg=f"n {n}, head {h}")


@pytest.mark.parametrize("word_units,lanes", [(4, 4), (2, 4), (1, 2)])
def test_beats_stream_at_the_ports_rate(word_units, lanes):
    """Key beats asked for every cycle of a memory that takes a request every cycle: the
    port carries a word every cycle -- a beat a cycle when a beat is a word, one every D / U
    cycles otherwise (a beat is not held a cycle between its last word and the next)."""
    attn = AttnHead(64, n_max=40, slots=1, heads=1, lanes=lanes, kv_port=True)
    cm = CardMemory(attn, word_w=UNIT * word_units, kv_base=0, outstanding=128)  # no answers
    taken, words, n = [], [], 96

    async def tb(ctx):
        ctx.set(cm.m_req_ready, 1)
        ctx.set(cm.k_req_valid, 1)
        for cyc in range(n):
            ctx.set(cm.k_req_key, (cyc * lanes) % 32)
            _, _, ready, valid = await ctx.tick().sample(cm.k_req_ready, cm.m_req_valid)
            taken.append(ready)
            words.append(valid)

    sim = Simulator(cm)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    per_beat = lanes // word_units
    assert sum(words[8:]) == n - 8  # a word every cycle once going
    assert sum(taken[8:]) >= (n - 8) // per_beat - 1
