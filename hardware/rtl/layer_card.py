"""The layer sequencer on the resident card: each linear of a layer dispatched by the card.

``LayerSeq`` (hardware/rtl/layer_seq.py) sends a linear out of its ``lin_*`` port in the
tile grid's format -- 32-bit block-fixed activations -- and takes the exact Stage B's float32
results back on ``res_*``. Here that port drives the resident top (hardware/rtl/resident.py)
itself, so once the host starts a token the card runs every layer, the layer math and every
linear, with no host step in between:

* ``LinDispatch`` replays, for linear id L, the register writes the driver makes for that
  layer on a card with the on-card layer sequencer and programming engine
  (``RailNetPCIeDriver.resident_dispatch``: the rail format, the layer's rails and codebook
  from card memory, its weight base, input length, output groups, go) through an AXI-Lite
  master; then it streams the sequencer's activation words with an activation of 0 at each
  of the layer's bubbles (a two-lane card's, placed when the layer was loaded; ``np.insert``
  positions), tlast on the stream's last beat, and hands the layer's results back.
* Its tables -- per linear: where its writes and bubbles are and how long its stream is --
  hold what the driver computed when it loaded the layers; the host writes them once
  (``t_*``).
* ``LayerCardTop`` is ``ResidentWeightTop`` with the sequencer and the dispatcher: the
  host's AXI-Lite and streams pass through while the dispatcher is idle; while it runs a
  linear it owns them (the host does not use them while a token runs).
* With ``kv_memory`` (the sequencer's ``kv_port``) the KV cache is in card memory too:
  ``CardMemory`` (hardware/rtl/card_mem.py) puts the weight fetch and the sequencer's KV
  writes and reads on the one memory port, which keeps the weight port's names
  (``w_req_*`` / ``w_resp_*``, a word of ``kv_memory["word_w"]`` bits) and adds a write
  (``w_req_we``, ``w_req_mask``, ``w_req_data``); a local layer's keys in a ring.

Evidence tier: SIMULATED.
"""

from __future__ import annotations

from amaranth import Module, Mux, Signal
from amaranth.lib import wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.layer_seq import LayerSeq

# a linear's table entry: its writes (start, count), its bubbles (start, count), the
# stream's beats (activations + bubbles)
_TAB = {"dstart": (0, 16), "dcount": (16, 8), "bstart": (24, 16), "bcount": (40, 16),
        "beats": (56, 24)}  # fmt: skip
TAB_W = 80
DISPATCH_W = 44  # register offset [32:44] | value [0:32]
T_TAB, T_WRITES, T_BUBBLES = 0, 1, 2


def tab_word(dstart: int, dcount: int, bstart: int, bcount: int, beats: int) -> int:
    """A linear's table entry (see ``_TAB``)."""
    out = 0
    for name, v in zip(_TAB, (dstart, dcount, bstart, bcount, beats), strict=True):
        lo, width = _TAB[name]
        if not 0 <= int(v) < 1 << width:
            raise ValueError(f"{name}={v} does not fit {width} bits")
        out |= int(v) << lo
    return out


def dispatch_word(offset: int, value: int) -> int:
    return (int(offset) & 0xFFF) << 32 | (int(value) & 0xFFFFFFFF)


class LinDispatch(wiring.Component):
    """The sequencer's linear port driven onto the resident top (module docstring)."""

    def __init__(self, ldepth: int = 256, ddepth: int = 1024, bdepth: int = 1024, words: int = 1,
                 batch: int = 1, k_split: int = 1, lanes: int = 1):  # fmt: skip
        self.ldepth, self.ddepth, self.bdepth = ldepth, ddepth, bdepth
        # lanes = P > 1: a result beat may carry P tokens' words (y_par: the card's result
        # lanes, a stream a layer unit), passed on whole (res_par) and counted P times
        self.lanes = lanes
        P = lanes  # noqa: N806
        # k_split = S (one sequence): an input slot's S parts a beat (the card's wide port),
        # the results as unsplit
        self.k_split = k_split
        # words = R: the card's results come R a beat (y_keep / res_keep: a prefix of them)
        self.words = words
        # batch = B: B sequences' activations a beat (the card's wide port), every token's
        # results back, each beat's token passed on (y_user / res_user)
        self.batch = batch
        B = batch  # noqa: N806
        super().__init__(
            {
                # the tables: t_sel 0 the per-linear entries, 1 the writes, 2 the bubbles
                "t_we": In(1),
                "t_sel": In(2),
                "t_addr": In(16),
                "t_data": In(TAB_W),
                # the sequencer's side
                "lin_data": In(32 * B * k_split),
                "lin_valid": In(1),
                "lin_ready": Out(1),
                "lin_last": In(1),
                "lin_id": In(16),
                "lin_rows": In(16),
                "res_data": Out(32 * words * P),
                "res_keep": Out(words),
                "res_valid": Out(1),
                "res_ready": In(1),
                **({"res_user": Out(range(B)), "y_user": In(range(B))} if B > 1 else {}),
                **({"res_par": Out(1), "y_par": In(1)} if P > 1 else {}),
                # the card's side: an AXI-Lite master (writes), the activation stream, results
                "awaddr": Out(12),
                "awvalid": Out(1),
                "awready": In(1),
                "wdata": Out(32),
                "wvalid": Out(1),
                "wready": In(1),
                "bvalid": In(1),
                "bready": Out(1),
                "x_data": Out(32 * B * k_split),
                "x_valid": Out(1),
                "x_ready": In(1),
                "x_last": Out(1),
                "y_data": In(32 * words * P),
                "y_keep": In(words, init=(1 << words) - 1),
                "y_valid": In(1),
                "y_ready": Out(1),
                "busy": Out(1),
            }
        )

    def elaborate(self, platform):
        m = Module()
        tab = Memory(shape=TAB_W, depth=self.ldepth, init=[])
        wrs = Memory(shape=DISPATCH_W, depth=self.ddepth, init=[])
        bub = Memory(shape=24, depth=self.bdepth, init=[])
        m.submodules.tab, m.submodules.wrs, m.submodules.bub = tab, wrs, bub
        tw, tr = tab.write_port(), tab.read_port(domain="sync")
        ww, wr = wrs.write_port(), wrs.read_port(domain="sync")
        bw, br = bub.write_port(), bub.read_port(domain="sync")
        for port, sel in ((tw, T_TAB), (ww, T_WRITES), (bw, T_BUBBLES)):
            m.d.comb += [
                port.en.eq(self.t_we & (self.t_sel == sel)),
                port.addr.eq(self.t_addr),
                port.data.eq(self.t_data),
            ]

        f = {name: Signal(width, name=f"t_{name}") for name, (_, width) in _TAB.items()}
        lid, rows = Signal(16), Signal(16)
        k = Signal(16)  # writes done / bubbles read
        sent = Signal(24)  # stream beats sent
        i = Signal(24)  # activations taken
        got = Signal(16)  # results passed on
        aw_pend, w_pend = Signal(), Signal()
        nb, nb_ok = Signal(24), Signal()  # the next bubble's position
        m.d.comb += [
            tr.addr.eq(lid),
            wr.addr.eq(f["dstart"] + k),
            br.addr.eq(f["bstart"] + k),
        ]
        awaddr, wdata = Signal(12), Signal(32)
        m.d.comb += [self.awaddr.eq(awaddr), self.wdata.eq(wdata)]
        last_beat = sent + 1 == f["beats"]

        with m.FSM():
            with m.State("IDLE"):
                with m.If(self.lin_valid):  # a linear's first word, not taken yet
                    m.d.sync += [lid.eq(self.lin_id), rows.eq(self.lin_rows), k.eq(0)]
                    m.next = "TAB"
            with m.State("TAB"):  # the table's read address (lid) settles
                m.next = "TAB2"
            with m.State("TAB2"):
                m.d.sync += [f[name].eq(tr.data[lo : lo + w]) for name, (lo, w) in _TAB.items()]
                m.next = "WFETCH"
            with m.State("WFETCH"):  # write k's word read (dstart + k)
                m.d.comb += self.busy.eq(1)
                with m.If(k == f["dcount"]):
                    m.d.sync += [k.eq(0), sent.eq(0), i.eq(0), nb_ok.eq(0)]
                    m.next = "BFETCH"
                with m.Else():
                    m.next = "WLATCH"
            with m.State("WLATCH"):
                m.d.comb += self.busy.eq(1)
                m.d.sync += [
                    awaddr.eq(wr.data[32:44]),
                    wdata.eq(wr.data[:32]),
                    aw_pend.eq(1),
                    w_pend.eq(1),
                ]
                m.next = "WRITE"
            with m.State("WRITE"):
                m.d.comb += [self.busy.eq(1), self.awvalid.eq(aw_pend), self.wvalid.eq(w_pend)]
                aw_done = ~aw_pend | self.awready
                w_done = ~w_pend | self.wready
                with m.If(self.awready):
                    m.d.sync += aw_pend.eq(0)
                with m.If(self.wready):
                    m.d.sync += w_pend.eq(0)
                with m.If(aw_done & w_done):
                    m.next = "WRESP"
            with m.State("WRESP"):
                m.d.comb += [self.busy.eq(1), self.bready.eq(1)]
                with m.If(self.bvalid):
                    m.d.sync += k.eq(k + 1)
                    m.next = "WFETCH"
            with m.State("BFETCH"):  # bubble k's position read (bstart + k)
                m.d.comb += self.busy.eq(1)
                with m.If(k == f["bcount"]):
                    m.d.sync += nb_ok.eq(0)
                    m.next = "STREAM"
                with m.Else():
                    m.next = "BLATCH"
            with m.State("BLATCH"):
                m.d.comb += self.busy.eq(1)
                m.d.sync += [nb.eq(br.data), nb_ok.eq(1)]
                m.next = "STREAM"
            with m.State("STREAM"):
                m.d.comb += [self.busy.eq(1), self.x_last.eq(last_beat)]
                bubble = nb_ok & (nb == i)
                with m.If(bubble):  # an activation of 0 before activation i
                    m.d.comb += [self.x_data.eq(0), self.x_valid.eq(1)]
                    with m.If(self.x_ready):
                        m.d.sync += [sent.eq(sent + 1), k.eq(k + 1), nb_ok.eq(0)]
                        m.next = "BNEXT"
                with m.Else():
                    m.d.comb += [
                        self.x_data.eq(self.lin_data),
                        self.x_valid.eq(self.lin_valid),
                        self.lin_ready.eq(self.x_ready),
                    ]
                    with m.If(self.lin_valid & self.x_ready):
                        m.d.sync += [sent.eq(sent + 1), i.eq(i + 1)]
                        with m.If(last_beat):
                            m.d.sync += got.eq(0)
                            m.next = "RESULTS"
            with m.State("BNEXT"):  # after a bubble: the stream's end, or the next bubble
                m.d.comb += self.busy.eq(1)
                with m.If(sent == f["beats"]):
                    m.d.sync += got.eq(0)
                    m.next = "RESULTS"
                with m.Else():
                    m.next = "BFETCH"
            with m.State("RESULTS"):
                m.d.comb += [
                    self.busy.eq(1),
                    self.res_data.eq(self.y_data),
                    self.res_keep.eq(self.y_keep),
                    self.res_valid.eq(self.y_valid),
                    self.y_ready.eq(self.res_ready),
                ]
                if self.batch > 1:
                    m.d.comb += self.res_user.eq(self.y_user)
                count = Signal(range(self.words * self.lanes + 1))  # the beat's results
                for n in range(self.words):
                    with m.If(self.y_keep[n]):  # (a prefix of a lane's words)
                        m.d.comb += count.eq(n + 1)
                if self.lanes > 1:  # every lane's token's: P times as many
                    m.d.comb += self.res_par.eq(self.y_par)
                    with m.If(self.y_par):
                        for n in range(self.words):
                            with m.If(self.y_keep[n]):
                                m.d.comb += count.eq((n + 1) * self.lanes)
                with m.If(self.y_valid & self.res_ready):
                    m.d.sync += got.eq(got + count)
                    with m.If(got + count >= rows * self.batch):  # every token's
                        m.next = "IDLE"
        return m


class LayerCardTop(wiring.Component):
    """``ResidentWeightTop(**card)`` with a ``LayerSeq(**seq)`` whose linears it dispatches
    itself (``LinDispatch``). The resident top's ports keep their names; the sequencer's
    host ports are ``seq_*``, the dispatcher's tables ``t_*``."""

    _SEQ_PORTS = ("host_we", "host_addr", "host_wdata", "host_rdata", "w_we", "w_addr",
                  "w_data", "p_we", "p_addr", "p_data", "pos", "start", "busy", "done",
                  "l_we", "l_addr", "l_data", "perf_run", "perf_lin", "perf_pc")  # fmt: skip
    # the resident top's ports the dispatcher takes over while it runs a linear
    _OWNED = ("s_axi_awaddr", "s_axi_awvalid", "s_axi_awready", "s_axi_wdata", "s_axi_wstrb",
              "s_axi_wvalid", "s_axi_wready", "s_axi_bvalid", "s_axi_bready", "s_axis_tdata",
              "s_axis_tvalid", "s_axis_tready", "s_axis_tlast", "m_axis_tvalid",
              "m_axis_tready")  # fmt: skip
    # a card with results R a beat (result_words), or batched: its wide streams are the
    # dispatcher's alone
    _WIDE = ("r_axis_sel", "r_axis_tdata", "r_axis_tkeep", "r_axis_tvalid", "r_axis_tready",
             "r_axis_tlast", "r_axis_tuser", "x_axis_sel", "x_axis_tdata", "x_axis_tvalid",
             "x_axis_tready", "x_axis_tlast")  # fmt: skip

    def __init__(self, seq: dict, ldepth: int = 256, ddepth: int = 1024, bdepth: int = 1024,
                 kv_memory: dict | None = None, **card):  # fmt: skip
        from hardware.rtl.resident import ResidentWeightTop

        if card.get("datapath") != "bf16w":
            raise ValueError("the layer sequencer drives the exact (bf16w) card")
        self.card = ResidentWeightTop(**card)
        R, B = self.card.result_words, self.card.batch  # noqa: N806
        if B > 1 and R < 2:
            raise ValueError("a batched layer card takes its results on the wide stream "
                             "(result_words > 1: each beat's token with it)")  # fmt: skip
        S = getattr(self.card, "k_split", 1)  # noqa: N806
        # seq["units"] = P > 1: P layer units side by side, B / P sequences each
        # (LayerSeqArray), not one sequencer running the batch's sequences in turn
        units = seq.get("units", 1)
        args = {k: v for k, v in seq.items() if k != "units"}
        args |= {"res_words": R, "batch": B, "k_split": S}
        # the card's result lanes (result_lanes = P): a stream a layer unit
        P = getattr(self.card, "result_lanes", 1)  # noqa: N806
        if P > 1 and units != P:
            raise ValueError("result lanes: one a layer unit (seq['units'] = result_lanes)")
        if units > 1:
            from hardware.rtl.layer_seq_array import LayerSeqArray

            self.seq = LayerSeqArray(units, **args, result_lanes=P)
        else:
            self.seq = LayerSeq(**args)
        self.disp = LinDispatch(ldepth, ddepth, bdepth, words=R, batch=B, k_split=S, lanes=P)
        # kv_memory: {"word_w", "kv_base", "windows" (a layer's sliding window or None),
        # "kv_first" (the attention's reads before the weight fetch)}
        self.cm = None
        if bool(kv_memory) != bool(seq.get("kv_port")):
            raise ValueError("kv_memory goes with the sequencer's kv_port")
        if kv_memory:
            from hardware.rtl.card_mem import CardMemory, slot_windows

            if self.card.weight_port != "external":
                raise ValueError("the KV cache shares the card-memory port: weight_port external")
            windows = kv_memory.get("windows")
            self.cm = CardMemory(
                self.seq.attn_probe(),
                weight_w=self.card.word_w,
                word_w=kv_memory.get("word_w"),
                kv_base=kv_memory["kv_base"],
                windows=slot_windows(windows, self.seq.kv_heads, B) if windows else None,
                kv_first=kv_memory.get("kv_first", False),
            )
        members = {}
        for name, mem in self.card.signature.members.items():
            if name in self._WIDE:
                continue
            members[name] = (In if mem.flow == wiring.In else Out)(mem.shape)
        if self.cm is not None:  # the one memory port, under the weight port's names
            for name, mem in self.cm.signature.members.items():
                if name.startswith("m_"):
                    port = {"m_rsp_valid": "w_resp_valid", "m_rsp_data": "w_resp_data"}.get(
                        name, "w_" + name[2:]
                    )
                    members[port] = (In if mem.flow == wiring.In else Out)(mem.shape)
        for name in self._SEQ_PORTS:
            mem = self.seq.signature.members[name]
            members[f"seq_{name}"] = (In if mem.flow == wiring.In else Out)(mem.shape)
        for name in ("t_we", "t_sel", "t_addr", "t_data"):
            members[name] = In(self.disp.signature.members[name].shape)
        super().__init__(members)
        # what RtlSimBridge and the driver read off the card
        for attr in ("act_w", "stream_w", "word_w", "load_w"):
            if hasattr(self.card, attr):
                setattr(self, attr, getattr(self.card, attr))
        if self.cm is not None:  # the card memory's words, the weights' in their low bits
            self.word_w = self.cm.word_w

    def hw_caps(self) -> dict:
        return self.card.hw_caps()

    def elaborate(self, platform):
        m = Module()
        card, seq, disp = self.card, self.seq, self.disp
        m.submodules.card, m.submodules.seq, m.submodules.disp = card, seq, disp
        own = disp.busy
        cm = self.cm
        if cm is not None:
            m.submodules.cm = cm
            for name, mem in cm.signature.members.items():
                if name.startswith("w_"):  # the weight fetch's side
                    if mem.flow == wiring.In:
                        m.d.comb += getattr(cm, name).eq(getattr(card, name))
                    else:
                        m.d.comb += getattr(card, name).eq(getattr(cm, name))
                elif name.startswith("m_"):  # the memory's side: the card's port
                    port = {"m_rsp_valid": "w_resp_valid", "m_rsp_data": "w_resp_data"}.get(
                        name, "w_" + name[2:]
                    )
                    if mem.flow == wiring.In:
                        m.d.comb += getattr(cm, name).eq(getattr(self, port))
                    else:
                        m.d.comb += getattr(self, port).eq(getattr(cm, name))
                else:  # the sequencer's KV write, the attention's requests and answers
                    if seq.signature.members[name].flow == wiring.Out:
                        m.d.comb += getattr(cm, name).eq(getattr(seq, name))
                    else:
                        m.d.comb += getattr(seq, name).eq(getattr(cm, name))
        for name, mem in card.signature.members.items():
            if name in self._OWNED or name in self._WIDE:
                continue
            if cm is not None and name.startswith(("w_req", "w_resp")):
                continue
            if mem.flow == wiring.In:
                m.d.comb += getattr(card, name).eq(getattr(self, name))
            else:
                m.d.comb += getattr(self, name).eq(getattr(card, name))
        # AXI-Lite writes: the host's, or the dispatcher's while it runs a linear
        m.d.comb += [
            card.s_axi_awaddr.eq(Mux(own, disp.awaddr, self.s_axi_awaddr)),
            card.s_axi_awvalid.eq(Mux(own, disp.awvalid, self.s_axi_awvalid)),
            card.s_axi_wdata.eq(Mux(own, disp.wdata, self.s_axi_wdata)),
            card.s_axi_wstrb.eq(Mux(own, 0xF, self.s_axi_wstrb)),
            card.s_axi_wvalid.eq(Mux(own, disp.wvalid, self.s_axi_wvalid)),
            card.s_axi_bready.eq(Mux(own, disp.bready, self.s_axi_bready)),
            self.s_axi_awready.eq(~own & card.s_axi_awready),
            self.s_axi_wready.eq(~own & card.s_axi_wready),
            self.s_axi_bvalid.eq(~own & card.s_axi_bvalid),
            disp.awready.eq(card.s_axi_awready),
            disp.wready.eq(card.s_axi_wready),
            disp.bvalid.eq(card.s_axi_bvalid),
            self.m_axis_tvalid.eq(~own & card.m_axis_tvalid),
        ]
        if card.batch == 1 and getattr(card, "k_split", 1) == 1:  # the host's, or the dispatcher's
            m.d.comb += [
                card.s_axis_tdata.eq(Mux(own, disp.x_data, self.s_axis_tdata)),
                card.s_axis_tvalid.eq(Mux(own, disp.x_valid, self.s_axis_tvalid)),
                card.s_axis_tlast.eq(Mux(own, disp.x_last, self.s_axis_tlast)),
                self.s_axis_tready.eq(~own & card.s_axis_tready),
                disp.x_ready.eq(card.s_axis_tready),
            ]
        else:  # the host's on s_axis, the dispatcher's an input's B a beat on x_axis
            m.d.comb += [
                card.s_axis_tdata.eq(self.s_axis_tdata),
                card.s_axis_tvalid.eq(~own & self.s_axis_tvalid),
                card.s_axis_tlast.eq(self.s_axis_tlast),
                self.s_axis_tready.eq(~own & card.s_axis_tready),
                card.x_axis_sel.eq(own),
                card.x_axis_tdata.eq(disp.x_data),
                card.x_axis_tvalid.eq(disp.x_valid),
                card.x_axis_tlast.eq(disp.x_last),
                disp.x_ready.eq(card.x_axis_tready),
            ]
            if card.batch > 1:  # each result beat's token
                m.d.comb += [disp.y_user.eq(card.r_axis_tuser), seq.res_user.eq(disp.res_user)]
            if getattr(card, "result_lanes", 1) > 1:  # a beat of every unit's token
                m.d.comb += [disp.y_par.eq(card.r_axis_tpar & card.r_axis_tvalid),
                             seq.res_par.eq(disp.res_par)]  # fmt: skip
        # results: to the dispatcher while it runs a linear -- R a beat on the card's wide
        # stream, or (the top-k unit's entries) a word a beat
        if card.result_words == 1:
            m.d.comb += [
                disp.y_data.eq(card.m_axis_tdata[:32]),
                disp.y_valid.eq(card.m_axis_tvalid),
                card.m_axis_tready.eq(Mux(own, disp.y_ready, self.m_axis_tready)),
            ]
        else:
            r_valid = card.r_axis_tvalid
            m.d.comb += [
                card.r_axis_sel.eq(own),
                disp.y_data.eq(Mux(r_valid, card.r_axis_tdata, card.m_axis_tdata[:32])),
                disp.y_keep.eq(Mux(r_valid, card.r_axis_tkeep, 1)),
                disp.y_valid.eq(r_valid | card.m_axis_tvalid),
                card.r_axis_tready.eq(disp.y_ready),
                card.m_axis_tready.eq(Mux(own, disp.y_ready & ~r_valid, self.m_axis_tready)),
            ]
        # the sequencer: its host ports out, its linear port to the dispatcher
        for name in self._SEQ_PORTS:
            mem = seq.signature.members[name]
            if mem.flow == wiring.In:
                m.d.comb += getattr(seq, name).eq(getattr(self, f"seq_{name}"))
            else:
                m.d.comb += getattr(self, f"seq_{name}").eq(getattr(seq, name))
        m.d.comb += [
            disp.t_we.eq(self.t_we),
            disp.t_sel.eq(self.t_sel),
            disp.t_addr.eq(self.t_addr),
            disp.t_data.eq(self.t_data),
            disp.lin_data.eq(seq.lin_data),
            disp.lin_valid.eq(seq.lin_valid),
            disp.lin_last.eq(seq.lin_last),
            disp.lin_id.eq(seq.lin_id),
            disp.lin_rows.eq(seq.lin_rows),
            seq.lin_ready.eq(disp.lin_ready),
            seq.res_data.eq(disp.res_data),
            seq.res_keep.eq(disp.res_keep),
            seq.res_valid.eq(disp.res_valid),
            disp.res_ready.eq(seq.res_ready),
        ]
        return m


__all__ = ["LayerCardTop", "LinDispatch", "dispatch_word", "tab_word"]
