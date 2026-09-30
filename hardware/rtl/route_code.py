"""Two-level route-id code: the resident card's weight stream in fewer bits.

The resident card streams one route id per weight (a codebook address, ``route_w`` bits:
13 for an 8,192-entry codebook). Weight values -- and so route ids -- are far from uniform:
on Gemma3 1B the 1,024 most frequent routes of a layer cover about 60% of its weights
(research/route_id_entropy.py). The two-level code sends each id as ``short_w`` bits if
it is an address below 2^short_w (the driver puts a layer's most frequent routes at the
codebook's lowest addresses), else ``route_w`` bits, with one flag bit per id saying which.
A beat -- one input, every tile's id -- is the ``tiles`` flags first, then the ids in tile
order; LSB first, one continuous bit stream per layer. At short_w = 10 and route_w = 13
that is 11.39 bits per weight over the whole model, against 13 (-12.4%).

Flags first because where id t starts -- tiles + t * short_w + (long ids before it) *
(route_w - short_w) -- is then a popcount of fixed bits. With each id's flag in front of
it instead, finding id t meant finding every id before it: a chain as long as the beat,
which on the 12-tile card was the critical path (37.94 MHz of 62.5).

``RouteCodeDecoder`` turns the stream of ``word_w``-bit card-memory words back into one
beat of ``tiles`` route ids per cycle. It keeps a bit buffer, LSB-aligned: a word is
appended at the buffer's fill level (which does not depend on this cycle's decode), and a
beat's bits are dropped from the bottom -- a beat is tiles x (1 + short_w) bits plus
(route_w - short_w) per long id, so that shift has only tiles + 1 amounts. The buffer
holds a worst-case beat and two words, so it never runs a beat short while words keep
coming. A decoded beat goes into an output register: the consumer's handshake and the
decode are separate paths (as one path, the first whole-card build met 51.6 MHz of 62.5).

The buffer is the decoder's area: alone on an ECP5-85F the decoder takes 2,431 LUT4 at 4
tiles (106.81 MHz) and 14,864 at 12 (63.58 MHz; research/route_decoder_pnr.py), most of it
the shifter that puts an incoming word at the fill level -- one decoder for many tiles does
not scale. ``ResidentWeightTop(route_code_groups=G)`` therefore gives each group of
tiles / G tiles its own decoder on its own stream (railnet/runtime/route_code.py:
encode_groups), fetched independently; the combined beat goes when every decoder has its
part. A window of whole words with an offset into the oldest (the beat shifted out by
the offset) took 8,812 LUT4 but 38.15 MHz: that shifter then sits on the loop from one
beat's length to the next beat's start, where here the flags are read straight from the
aligned buffer.
"""

from __future__ import annotations

from amaranth import Cat, Const, Module, Mux, Signal
from amaranth.lib import wiring
from amaranth.lib.wiring import In, Out

from railnet.runtime.route_code import encode_stream, stream_bits


class RouteCodeDecoder(wiring.Component):
    """Words of a two-level-coded stream in, one beat of ``tiles`` route ids out per cycle.

    ``in_*``: the prefetch FIFO's read side (``in_ready`` pops a word). ``out_data`` is
    Cat(id_0, ..., id_{tiles-1}), ``route_w`` bits each, as the uncoded stream's words.
    ``clear`` empties the buffer (the start of a layer's stream).
    """

    def __init__(self, word_w: int, tiles: int, route_w: int, short_w: int):
        if not 0 < short_w < route_w:
            raise ValueError("short_w must be between 1 and route_w - 1")
        self.word_w, self.tiles, self.route_w, self.short_w = word_w, tiles, route_w, short_w
        self.max_beat = tiles * (1 + route_w)
        # Room for a worst-case beat plus two words: a word goes in whenever at least one
        # word's room is left, so the fill level stays above a beat's worth and a beat
        # comes out every cycle as long as words arrive faster than beats use them.
        self.buf_w = self.max_beat + 2 * word_w
        super().__init__(
            {
                "in_data": In(word_w),
                "in_valid": In(1),
                "in_ready": Out(1),
                "out_data": Out(tiles * route_w),
                "out_valid": Out(1),
                "out_ready": In(1),
                "clear": In(1),
            }
        )

    def elaborate(self, platform):
        m = Module()
        t_n, rw, sw = self.tiles, self.route_w, self.short_w
        buf = Signal(self.buf_w)
        count = Signal(range(self.buf_w + 1))  # valid bits in buf, from bit 0

        # Decode the beat at the bottom of the buffer: its tiles flag bits first, then the
        # ids. Id t starts at tiles + t * sw + (long ids before it) * (rw - sw): the count of
        # flags below t, a small popcount per tile -- no chain through the ids before it.
        flags = buf[:t_n]
        ids = []
        for t in range(t_n):
            n_before = Signal(range(t + 1), name=f"n_long_{t}")
            m.d.comb += n_before.eq(sum(flags[i] for i in range(t)) if t else 0)
            rid = Signal(rw, name=f"id_{t}")
            with m.Switch(n_before):
                for n in range(t + 1):
                    p = t_n + t * sw + n * (rw - sw)
                    with m.Case(n):
                        m.d.comb += rid.eq(
                            Mux(flags[t], buf[p : p + rw], Cat(buf[p : p + sw], Const(0, rw - sw)))
                        )
            ids.append(rid)
        n_long = Signal(range(t_n + 1))
        m.d.comb += n_long.eq(sum(flags[i] for i in range(t_n)))
        # the beat's length: tiles + 1 constants (an arithmetic form maps to a multiplier)
        beat_len = Signal(range(self.max_beat + 1))
        with m.Switch(n_long):
            for n in range(t_n + 1):
                with m.Case(n):
                    m.d.comb += beat_len.eq(t_n * (1 + sw) + n * (rw - sw))

        # the output register: a decoded beat waits here for the consumer
        out_valid = Signal()
        out_data = Signal(t_n * rw)
        decoded = Signal()  # the whole beat at the bottom of the buffer is in
        consume = Signal()  # it moves to the output register
        refill = Signal()
        m.d.comb += [
            self.out_data.eq(out_data),
            self.out_valid.eq(out_valid & ~self.clear),
            # a beat is at least its flags plus tiles short ids long, so while some flags
            # are missing (read as 0) the length still lies past the fill level, and once
            # they are all in it is exact: a beat is decoded only when all of it is in
            decoded.eq(beat_len <= count),
            consume.eq(decoded & (~out_valid | self.out_ready)),
            # the word goes in at the current fill level, whatever this cycle consumes
            self.in_ready.eq((count <= self.buf_w - self.word_w) & ~self.clear),
            refill.eq(self.in_ready & self.in_valid),
        ]
        filled = Signal(self.buf_w)
        m.d.comb += filled.eq(Mux(refill, buf | (self.in_data << count)[: self.buf_w], buf))
        dropped = Signal(self.buf_w)
        with m.Switch(n_long):
            for n in range(t_n + 1):
                with m.Case(n):
                    m.d.comb += dropped.eq(filled >> (t_n * (1 + sw) + n * (rw - sw)))
        with m.If(self.clear):
            m.d.sync += [buf.eq(0), count.eq(0), out_valid.eq(0)]
        with m.Else():
            m.d.sync += [
                buf.eq(Mux(consume, dropped, filled)),
                count.eq(count + Mux(refill, self.word_w, 0) - Mux(consume, beat_len, 0)),
            ]
            with m.If(consume):
                m.d.sync += [out_valid.eq(1), out_data.eq(Cat(*ids))]
            with m.Elif(self.out_ready):
                m.d.sync += out_valid.eq(0)
        return m


__all__ = ["RouteCodeDecoder", "encode_stream", "stream_bits"]
