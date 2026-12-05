"""Several layer units side by side: a batch's sequences not run one after another.

A batched ``LayerSeq`` (hardware/rtl/layer_seq.py) runs every instruction but a linear once
for each of its B sequences in turn -- norms, rotary, the KV cache, attention, GELU, the adds
-- so its layer math grows with B while the card's linears do not: on thousands of tiles a
batch's tokens wait on the one sequencer (research/main_design.py, ``layer_units``).
``LayerSeqArray(units=P, batch=B)`` is P sequencers of B / P sequences each, every one with
its own vector memory, units and KV slots, running the same program at once; to the card it
is one batched sequencer of B sequences, the same ports:

* a host address names sequence s's vmem word as before (s * vdepth + word): unit
  s // (B / P) holds it; the norm scales, the program and the linears' exponent offsets
  (``w_*``, ``p_*``, ``l_*``) go to every unit; ``pos`` is each sequence's, as before;
* a linear goes out once for all B sequences: each unit's beat (its sequences' words) waits
  until every unit has one, then they leave together as one beat of B words, sequence s's
  at bits [32 s, 32 s + 32) -- the units meet at every linear and run apart in between;
* the results come back token by token: a beat's token (``res_user``) names its unit and
  the sequence there; raw results (the LM head's top-k words, without a token) go to the
  units in order, each its sequences' m words;
* ``done`` pulses once the last unit reaches END; ``perf_*`` are unit 0's.

Each unit's arithmetic is the sequencer's own, so every sequence's bits are what one
sequencer would give it. A prefill program (``gemma3_program(prefill=True)``: every token in
the first sequence's KV slots) needs those slots in one unit -- a batch of prompt tokens on
one unit, not across units -- unless the caches are in card memory (``kv_port``): a
prefill KVW or ATTN's slots (``kv_shared``) are then the batch's first, whichever unit asks,
and a prefill ATTN starts on every unit at once (``attn_go``), once each unit has reached it
-- every key of the pass written -- so a prompt's tokens spread over the units.

With ``kv_port`` the units' KV caches are in card memory behind one port, as one batched
sequencer's would be (``attn_probe``: the batch's slots, sequence after sequence): unit u's
slot s is the batch's slot u * (layers * kv_heads * B / P) + s. A KV write, a key beat's
request and a value beat's are each taken from one unit a cycle, round robin, and an
owner FIFO a side sends each in-order answer back to the unit that asked; each unit
still asks no more than ``kv_fifo`` beats ahead of what it has used. A write is on the port
the cycle it is taken, so a unit's reads after its writes find them.
"""

from __future__ import annotations

from amaranth.hdl import Cat, Const, Module, Mux, Signal
from amaranth.lib import wiring
from amaranth.lib.fifo import SyncFIFO
from amaranth.lib.wiring import In, Out

from hardware.rtl.layer_seq import LayerSeq

# the sequencer's ports every unit takes as they are
_BROADCAST = ("w_we", "w_addr", "w_data", "p_we", "p_addr", "p_data", "l_we", "l_addr",
              "l_data", "start")  # fmt: skip


class LayerSeqArray(wiring.Component):
    """``units`` sequencers ``LayerSeq(**seq, batch=batch // units)`` behind one batched
    sequencer's ports (see the module docstring)."""

    def __init__(self, units: int, batch: int, result_lanes: int = 1, **seq):
        if units < 2 or batch % units:
            raise ValueError("units: at least two, each the same number of the batch's sequences")
        # result_lanes = units: a result beat may carry every unit's token (res_par: the card's
        # result lanes, ResultGatherConcentrator lanes), unit u's words in lane u, the round
        # (its token there) on res_user -- each unit takes its own the same cycle
        if result_lanes not in (1, units):
            raise ValueError("result lanes: one a unit")
        self.result_lanes = result_lanes
        if seq.get("k_split", 1) > 1:
            raise ValueError("several layer units take no K-split")
        self.kv_port = bool(seq.get("kv_port"))
        self.units, self.batch, self.per = units, batch, batch // units
        self.seqs = [LayerSeq(**(seq | {"batch": self.per})) for _ in range(units)]
        u0 = self.seqs[0]
        self.vdepth = u0.vdepth
        for attr in ("hidden", "inter", "heads", "kv_heads", "head_dim", "layers", "n_max",
                     "kv_v32", "kv_fifo"):  # fmt: skip
            setattr(self, attr, getattr(u0, attr))
        members = {}
        for name, mem in u0.signature.members.items():  # with their init (res_keep: all)
            members[name] = (In if mem.flow == wiring.In else Out)(mem.shape, init=mem.init)
        B = batch  # noqa: N806
        members |= {
            "host_addr": In(range(self.vdepth * B)),
            "pos": In(16 * B),
            "lin_data": Out(32 * B),
            "res_user": In(range(B)),
        }
        if result_lanes > 1:
            members |= {
                "res_data": In(len(u0.res_data) * result_lanes),
                "res_par": In(1),
            }
        if self.kv_port:  # the batch's slots on the one port
            self.unit_slots = self.layers * self.kv_heads * self.per
            nslot = range(max(2, self.unit_slots * units))
            members |= {"kv_wr_slot": Out(nslot), "k_req_slot": Out(nslot),
                        "v_req_slot": Out(nslot)}  # fmt: skip
        super().__init__(members)

    def attn_probe(self):
        """The attention unit's ports and layout with every sequence's slots (CardMemory)."""
        return self.seqs[0].attn_probe(self.batch)

    def elaborate(self, platform):
        m = Module()
        units, per, seqs = self.units, self.per, self.seqs
        for u, sq in enumerate(seqs):
            m.submodules[f"unit{u}"] = sq
        u0 = seqs[0]
        span = per * self.vdepth  # a unit's host addresses

        # ---- the host's side: each word to its sequence's unit; the rest to every unit ----
        h_unit = Signal(range(units))
        for u in range(1, units):
            with m.If(self.host_addr >= u * span):
                m.d.comb += h_unit.eq(u)
        h_unit_d = Signal(range(units))  # the read's unit, with its data a cycle later
        m.d.sync += h_unit_d.eq(h_unit)
        rdata = u0.host_rdata
        for u, sq in enumerate(seqs):
            m.d.comb += [
                sq.host_we.eq(self.host_we & (h_unit == u)),
                sq.host_addr.eq(self.host_addr - u * span),
                sq.host_wdata.eq(self.host_wdata),
                sq.pos.eq(self.pos[16 * per * u : 16 * per * (u + 1)]),
            ]
            for name in _BROADCAST:
                m.d.comb += getattr(sq, name).eq(getattr(self, name))
            if u:
                rdata = Mux(h_unit_d == u, sq.host_rdata, rdata)
        m.d.comb += self.host_rdata.eq(rdata)

        # ---- a run: done once every unit has reached END ----
        fin = Signal(units)
        now = fin | Cat(*[sq.done for sq in seqs])
        with m.If(self.start):
            m.d.sync += fin.eq(0)
        with m.Elif(now.all()):
            m.d.comb += self.done.eq(1)
            m.d.sync += fin.eq(0)
        with m.Else():
            m.d.sync += fin.eq(now)
        m.d.comb += [
            self.busy.eq(Cat(*[sq.busy for sq in seqs]).any() | fin.any()),
            self.perf_run.eq(u0.perf_run),
            self.perf_lin.eq(u0.perf_lin),
            self.perf_pc.eq(u0.perf_pc),
        ]

        # ---- a linear's input: one beat once every unit has its own ----
        all_v = Cat(*[sq.lin_valid for sq in seqs]).all()
        fire = all_v & self.lin_ready
        m.d.comb += [
            self.lin_valid.eq(all_v),
            self.lin_data.eq(Cat(*[sq.lin_data for sq in seqs])),
            self.lin_last.eq(u0.lin_last),
            self.lin_id.eq(u0.lin_id),
            self.lin_rows.eq(u0.lin_rows),
            self.lin_exp.eq(u0.lin_exp),
            self.lin_raw.eq(u0.lin_raw),
        ]
        for sq in seqs:
            m.d.comb += sq.lin_ready.eq(fire)
        # a prefill ATTN: every unit's starts once each has written its tokens' keys
        all_wait = Cat(*[sq.attn_wait for sq in seqs]).all()
        for sq in seqs:
            m.d.comb += sq.attn_go.eq(all_wait)

        # ---- its results: a beat to its token's unit; raw ones to the units in order ----
        raw, rows = Signal(), Signal(16)  # the linear's, kept while its results come back
        r_unit, r_got = Signal(range(units)), Signal(24)  # raw: the unit taking, its words
        with m.If(fire):
            m.d.sync += [raw.eq(u0.lin_raw), rows.eq(u0.lin_rows), r_unit.eq(0), r_got.eq(0)]
        R = len(self.res_keep)  # noqa: N806
        count = Signal(range(R + 1))  # the beat's words (res_keep is a prefix)
        for n in range(R):
            with m.If(self.res_keep[n]):
                m.d.comb += count.eq(n + 1)
        t_unit = Signal(range(units))  # the beat's token's unit
        for u in range(1, units):
            with m.If(self.res_user >= u * per):
                m.d.comb += t_unit.eq(u)
        to = Mux(raw, r_unit, t_unit)
        ready = 0
        lanes = self.result_lanes > 1
        par = self.res_par if lanes else Const(0, 1)
        rw = len(u0.res_data)  # a unit's words a beat
        for u, sq in enumerate(seqs):
            lane = self.res_data[rw * u : rw * (u + 1)] if lanes else self.res_data
            m.d.comb += [
                # a lanes beat: every unit its lane; else the beat's token's unit, lane 0
                sq.res_data.eq(Mux(par, lane, self.res_data[:rw])),
                sq.res_keep.eq(self.res_keep),
                sq.res_valid.eq(self.res_valid & (par | (to == u))),
            ]
            if per > 1:  # lanes: the round is each unit's token
                m.d.comb += sq.res_user.eq(Mux(par, self.res_user, self.res_user - u * per))
            ready = Mux(to == u, sq.res_ready, ready)
        all_ready = Cat(*[sq.res_ready for sq in seqs]).all()
        m.d.comb += self.res_ready.eq(Mux(par, all_ready, ready))
        with m.If(raw & self.res_valid & self.res_ready):
            with m.If(r_got + count >= rows * per):
                m.d.sync += [r_unit.eq(r_unit + 1), r_got.eq(0)]
            with m.Else():
                m.d.sync += r_got.eq(r_got + count)
        if self.kv_port:
            self._kv(m)
        return m

    def _kv(self, m: Module) -> None:
        """The units' KV writes and requests onto the one port, the answers back."""
        seqs, units, ps = self.seqs, self.units, self.unit_slots

        def pick(valids, name):
            """Round robin: the first valid one from a pointer moved past each one taken."""
            ptr, grant = (
                Signal(range(units), name=f"{name}_ptr"),
                Signal(range(units), name=f"{name}_grant"),
            )
            with m.Switch(ptr):
                for p in range(units):
                    with m.Case(p):
                        for r in reversed([(p + i) % units for i in range(units)]):
                            with m.If(valids[r]):
                                m.d.comb += grant.eq(r)
            return ptr, grant

        def sel(name, grant):
            out = getattr(seqs[0], name)
            for u in range(1, units):
                out = Mux(grant == u, getattr(seqs[u], name), out)
            return out

        # the writes
        wv = [sq.kv_wr_valid for sq in seqs]
        w_ptr, w_g = pick(wv, "kv_wr")
        w_any = Cat(*wv).any()
        w_fields = ["kv_wr_value", "kv_wr_key", "kv_wr_chunk", "kv_wr_data"]
        if "kv_wr_base" in seqs[0].signature.members:
            w_fields.append("kv_wr_base")
            m.d.comb += self.kv_lost.eq(Cat(*[sq.kv_lost for sq in seqs]).any())
        for name in w_fields:
            m.d.comb += getattr(self, name).eq(sel(name, w_g))
        m.d.comb += [
            self.kv_wr_valid.eq(w_any),
            self.kv_wr_slot.eq(sel("kv_wr_slot", w_g) + Mux(sel("kv_shared", w_g), 0, w_g * ps)),
        ]
        for u, sq in enumerate(seqs):
            m.d.comb += [
                sq.kv_wr_ready.eq(self.kv_wr_ready & w_any & (w_g == u)),
                sq.kv_wr_pending.eq(self.kv_wr_pending),
            ]
        with m.If(w_any & self.kv_wr_ready):
            m.d.sync += w_ptr.eq(Mux(w_g == units - 1, 0, w_g + 1))

        # the key and value beats' requests, each one's unit kept for its answer
        for side, idx in (("k", "chunk"), ("v", "group")):
            owners = SyncFIFO(width=max(1, (units - 1).bit_length()),
                              depth=units * seqs[0].kv_fifo)  # fmt: skip
            m.submodules[f"{side}_owners"] = owners
            rv = [getattr(sq, f"{side}_req_valid") for sq in seqs]
            r_ptr, r_g = pick(rv, f"{side}_req")
            r_any = Cat(*rv).any() & owners.w_rdy
            take = r_any & getattr(self, f"{side}_req_ready")
            m.d.comb += [
                getattr(self, f"{side}_req_valid").eq(r_any),
                getattr(self, f"{side}_req_slot").eq(
                    sel(f"{side}_req_slot", r_g) + Mux(sel("kv_shared", r_g), 0, r_g * ps)
                ),
                getattr(self, f"{side}_req_key").eq(sel(f"{side}_req_key", r_g)),
                getattr(self, f"{side}_req_{idx}").eq(sel(f"{side}_req_{idx}", r_g)),
                owners.w_data.eq(r_g),
                owners.w_en.eq(take),
            ]
            with m.If(take):
                m.d.sync += r_ptr.eq(Mux(r_g == units - 1, 0, r_g + 1))
            rsp_v = getattr(self, f"{side}_rsp_valid")
            m.d.comb += owners.r_en.eq(rsp_v)
            for u, sq in enumerate(seqs):
                m.d.comb += [
                    getattr(sq, f"{side}_req_ready").eq(take & (r_g == u)),
                    getattr(sq, f"{side}_rsp_valid").eq(rsp_v & (owners.r_data == u)),
                    getattr(sq, f"{side}_rsp_data").eq(getattr(self, f"{side}_rsp_data")),
                ]
                if side == "v" and "v_rsp_base" in sq.signature.members:
                    m.d.comb += sq.v_rsp_base.eq(self.v_rsp_base)


__all__ = ["LayerSeqArray"]
