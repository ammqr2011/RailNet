"""Driver <-> RTL co-simulation: the real RailNetTop behind the driver's bridge API.

``RailNetPCIeDriver`` talks to a card through a *bridge*: ``write_csr`` /
``read_csr`` for the AXI-Lite registers, ``stream_activations`` for the H2C
AXI-Stream and ``read_results`` for the C2H one. On a card that is LitePCIe;
without one it was ``MockPCIeBridge``, a behavioural model written alongside
the driver -- which can only confirm that the driver agrees with a model of
itself, never with the RTL.

``RtlSimBridge`` implements the same four calls by running ``RailNetTop`` in
the Amaranth simulator on a background thread: each call becomes real AXI-Lite
or AXI-Stream handshakes on the design's ports, clock cycle by clock cycle, and
every beat the design presents on ``m_axis`` is captured (``m_axis_tready`` is
held high, as a C2H DMA engine that always has a free buffer would). The
driver's *hardware* code path therefore runs unchanged against the RTL.

Evidence tier: SIMULATED (RTL simulation). No PCIe link, DMA engine, clock
crossing or board is involved.
"""

from __future__ import annotations

import collections
import queue
import threading
from typing import Any

import numpy as np
from amaranth.sim import Simulator

from hardware.rtl.top import RailNetTop
from railnet.runtime.route_code import word_ints

_STOP = object()


class RtlSimBridge:
    hardware_backend = "rtlsim"
    # Wall-clock seconds the driver may wait for "done": a simulated pass runs
    # at a few thousand cycles per second, not at a card's clock rate.
    default_timeout = 600.0

    def __init__(
        self,
        num_tiles: int = 4,
        rails: int = 16,
        codebook_depth: int = 32,
        route_depth: int = 64,
        max_wait_cycles: int = 20000,
        weight_stream: bool = False,
        resident_words: int = 0,
        x_depth: int = 2048,
        prog_words: int = 1024,
        weight_port: str = "onchip",
        fifo_depth: int = 16,
        dram_latency: int = 20,
        dram_interval: int = 1,
        datapath: str = "int8",
        lanes: int = 3,
        codebook_banks: int = 2,
        route_w: int = 16,
        card_top: bool = False,
        core_period: float = 1.3e-8,
        prog_port: str = "onchip",
        fp16_rails: bool = False,
        overlap: bool = False,
        codebook_share: int = 1,
        route_code_short: int = 0,
        rail_share: bool = False,
        route_code_groups: int = 1,
        term_reg: bool = False,
        batch: int = 1,
        rmw_reg: bool = False,
        hold_results: bool = False,
        mem_limit: int = 65536,
        abort: bool = True,
        acc_lanes: int | None = None,
        defer_depth: int = 32,
        prog_entries: int = 1,
        topk: int = 0,
        layer_seq: dict | None = None,
        prog_overlap: bool = False,
        result_words: int = 1,
        wide_x: bool = False,
        stage_b_rate: int = 1,
        k_split: int = 1,
        result_lanes: int = 1,
        cb_side: int = 0,
        acc_split: int = 0,
    ):
        # cb_side: two-term codebook words and a side table of that many third terms
        # (hardware/rtl/bf16w_tile.py RouteDecoderN side) -- the resident tops
        side_kw = ({"cb_side": cb_side} if cb_side else {}) | (
            {"acc_split": acc_split} if acc_split else {}
        )
        if (cb_side or acc_split) and not resident_words:
            raise NotImplementedError("the co-simulation builds these options on the resident card")
        # wide_x (batch > 1): the activations go in on the card's wide port (x_axis), an
        # input's B activations a beat, as the card's own dispatcher sends them -- the host's
        # s_axis takes them a token a beat
        if wide_x and batch < 2:
            raise ValueError("wide_x streams a batched card's inputs (batch > 1)")
        self.wide_x = bool(wide_x)
        # layer_seq: LayerSeq's arguments -- the resident top with the layer sequencer, which
        # dispatches each linear itself (hardware/rtl/layer_card.py: LayerCardTop); its units
        # on their clock enable (this simulator orders a gated clock's edge late)
        if layer_seq is not None and layer_seq.get("unit_clock", "enable") != "enable":
            raise ValueError("the Amaranth simulator runs the layer units on their enable")
        # hold_results: m_axis_tready only while the host reads results (read_results), as
        # the board's FramePad holds them back until armed; otherwise always ready.
        self.hold_results = bool(hold_results)
        # card_top: RailNetCardTop -- the resident top in its own clock domain behind the
        # PCIe-side CDC FIFOs; the bench runs on the host clock, the core on a different one.
        self.domain = "host" if card_top else "sync"
        self.core_period = core_period
        if card_top:
            if not resident_words:
                raise NotImplementedError("the card top is the resident-weight accelerator")
            from hardware.rtl.card import RailNetCardTop

            self.dut = RailNetCardTop(
                num_tiles=num_tiles,
                rails=rails,
                codebook_depth=codebook_depth,
                weight_words=resident_words,
                x_depth=x_depth,
                prog_words=prog_words,
                weight_port=weight_port,
                fifo_depth=fifo_depth,
                datapath=datapath,
                lanes=lanes,
                codebook_banks=codebook_banks,
                route_w=route_w,
                prog_port=prog_port,
                fp16_rails=fp16_rails,
                overlap=overlap,
                codebook_share=codebook_share,
                route_code_short=route_code_short,
                rail_share=rail_share,
                route_code_groups=route_code_groups,
                term_reg=term_reg,
                batch=batch,
                rmw_reg=rmw_reg,
                mem_limit=mem_limit,
                abort=abort,
                acc_lanes=acc_lanes,
                defer_depth=defer_depth,
                prog_entries=prog_entries,
                topk=topk,
                prog_overlap=prog_overlap,
                result_words=result_words,
                stage_b_rate=stage_b_rate,
                **side_kw,
            )
        elif resident_words:
            from hardware.rtl.resident import ResidentWeightTop

            # Card-side weight memory + fetch engine in front of a streaming core.
            top = ResidentWeightTop
            if layer_seq is not None:
                from functools import partial

                from hardware.rtl.layer_card import LayerCardTop

                top = partial(LayerCardTop, layer_seq)
            self.dut = top(
                num_tiles=num_tiles,
                rails=rails,
                codebook_depth=codebook_depth,
                weight_words=resident_words,
                x_depth=x_depth,
                prog_words=prog_words,
                weight_port=weight_port,
                fifo_depth=fifo_depth,
                datapath=datapath,
                lanes=lanes,
                codebook_banks=codebook_banks,
                route_w=route_w,
                prog_port=prog_port,
                fp16_rails=fp16_rails,
                overlap=overlap,
                codebook_share=codebook_share,
                route_code_short=route_code_short,
                rail_share=rail_share,
                route_code_groups=route_code_groups,
                term_reg=term_reg,
                batch=batch,
                rmw_reg=rmw_reg,
                mem_limit=mem_limit,
                abort=abort,
                acc_lanes=acc_lanes,
                defer_depth=defer_depth,
                prog_entries=prog_entries,
                topk=topk,
                prog_overlap=prog_overlap,
                result_words=result_words,
                stage_b_rate=stage_b_rate,
                **({"k_split": k_split} if k_split > 1 else {}),
                **({"result_lanes": result_lanes} if result_lanes > 1 else {}),
                **side_kw,
            )
        else:
            if topk:
                raise ValueError("the top-k unit is on the resident card's results")
            self.dut = RailNetTop(
                num_tiles=num_tiles,
                rails=rails,
                codebook_depth=codebook_depth,
                route_depth=route_depth,
                weight_stream=weight_stream,
                datapath=datapath,
                lanes=lanes,
                codebook_banks=codebook_banks,
                route_w=route_w,
                fp16_rails=fp16_rails,
                overlap=overlap,
                codebook_share=codebook_share,
                rail_share=rail_share,
                term_reg=term_reg,
                batch=batch,
                rmw_reg=rmw_reg,
                acc_lanes=acc_lanes,
                defer_depth=defer_depth,
                prog_entries=prog_entries,
                stage_b_rate=stage_b_rate,
                k_split=k_split,
            )
        # The configuration the RTL reports in its capability registers (0x60-0x7C,
        # railnet/runtime/card_caps.py), which a driver can also read back itself.
        self.hw_caps = self.dut.hw_caps()
        self.max_wait_cycles = max_wait_cycles
        self.is_connected = True
        self.link_up = True
        self.cycles = 0
        self.beats_in = 0
        self.beats_out = 0
        self.csr_writes = 0
        self.csr_reads = 0
        # External weight memory ("DRAM") model: in-order responses dram_latency
        # cycles after a request, at most one request accepted every
        # dram_interval cycles. Weights are DMAed into it by the host directly.
        self.external = bool(resident_words) and weight_port == "external"
        self.dram: dict[int, int] = {}
        self.dram_latency = int(dram_latency)
        self.dram_interval = max(1, int(dram_interval))
        self._dram_q: collections.deque = collections.deque()
        self._dram_last_accept = -(10**9)
        self._load_addr = 0
        self._load_target = 0
        self.dram_reads = 0
        # dram_dead: the DRAM takes requests and never answers them (a controller fault)
        self.dram_dead = False
        self.words_loaded = 0
        self._out = collections.deque()
        self._requests: queue.Queue = queue.Queue()
        self._replies: queue.Queue = queue.Queue()
        self._error: BaseException | None = None

        sim = Simulator(self.dut)
        if card_top:
            sim.add_clock(1e-8, domain="host")  # 100 MHz PCIe-side clock
            sim.add_clock(core_period, domain="core")  # a different, unrelated core clock
        else:
            sim.add_clock(1e-8)
        sim.add_testbench(self._bench)
        if card_top and self.external:
            # the card DRAM sits on the core side: answer its port on the core clock
            sim.add_testbench(self._dram_core, background=True)
        self._thread = threading.Thread(target=self._run, args=(sim,), daemon=True)
        self._thread.start()

    # ---- driver-facing bridge API -------------------------------------

    def write_csr(self, offset: int, value: int) -> None:
        self.csr_writes += 1
        if offset == 0x44:  # REG_LOAD_ADDR (hardware/rtl/resident.py)
            self._load_addr = int(value)
        elif offset == 0x4C:  # REG_LOAD_TARGET
            self._load_target = int(value) & 1
        self._call("write", offset, int(value) & 0xFFFFFFFF)

    def read_csr(self, offset: int) -> int:
        self.csr_reads += 1
        return self._call("read", offset)

    def stream_activations(self, x: np.ndarray, timeout: float | None = None) -> None:
        # Two's complement in the activation field: 16 bits (INT8 grid), 32 (BF16-weight).
        mask = (1 << getattr(self.dut, "act_w", 16)) - 1
        beats = [int(v) & mask for v in np.asarray(x).astype(np.int64)]
        self._call("stream", beats)

    def stream_words(self, words, timeout: float | None = None) -> None:
        """Full-width s_axis beats (a weight-stream beat is wider than 16 bits)."""
        mask = (1 << self.dut.stream_w) - 1
        self._call("stream", [int(w) & mask for w in words])

    def load_words(self, words, timeout: float | None = None) -> None:
        """Weight words into card memory over the load stream (a host DMA into
        card DRAM at model load, on a real card)."""
        words = word_ints(words)
        if self.external and self._load_target == 0:
            # weights go to card DRAM by host DMA, not through the card's load stream
            for i, w in enumerate(words):
                self.dram[self._load_addr + i] = w
            self._load_addr += len(words)
        else:
            self._call("load", words)
        self.words_loaded += len(words)

    def read_results(
        self, num_outputs: int, scale: float = 1.0, timeout: float | None = None
    ) -> np.ndarray:
        words = self._call("results", int(num_outputs))
        # 32-bit two's complement, whatever signedness the port was declared with.
        raw = np.array([int(w) & 0xFFFFFFFF for w in words], dtype=np.uint32)
        return raw.view(np.int32).astype(np.float64) * scale

    def drain_results(self, cycles: int = 64) -> int:
        """Run ``cycles`` cycles and drop every result word received: the host's side of
        an abort, whose results were never read. Returns how many were dropped."""
        return self._call("drain", int(cycles))

    # ---- the layer sequencer (layer_seq=...) ----------------------------

    def seq_write(self, port: str, entries) -> None:
        """Write ``(addr, value)`` entries to one of the sequencer's memories (``host``:
        vmem, ``w``: the norms' scales, ``p``: the program, ``l``: the linears' exponent
        offsets) or, with ``port="t0"/"t1"/"t2"``, the dispatcher's tables."""
        self._call("seq_write", port, [(int(a), int(v)) for a, v in entries])

    def seq_read(self, addrs) -> list:
        """vmem words."""
        return self._call("seq_read", [int(a) for a in addrs])

    def seq_perf(self) -> dict:
        """The last run's cycles (``run``), of them those in its linears (``lin``), and the
        instruction it is on (``pc``)."""
        return self._call("seq_perf")

    def seq_run(self, pos, max_cycles: int = 2_000_000) -> int:
        """Run the program for position ``pos`` (a batched sequencer: each sequence's, a
        list); the cycles to its END."""
        if not isinstance(pos, int):
            pos = sum(int(p) << (16 * s) for s, p in enumerate(pos))
        return self._call("seq_run", int(pos), int(max_cycles))

    def get_link_status(self) -> dict[str, Any]:
        return {"link_up": True, "backend": "rtlsim", "cycles": self.cycles}

    def close(self) -> None:
        if self._thread.is_alive():
            self._requests.put(_STOP)
            self._thread.join(timeout=10)

    # ---- simulation side ----------------------------------------------

    def _call(self, *req):
        if self._error is not None:
            raise RuntimeError("RTL simulation thread failed") from self._error
        self._requests.put(req)
        kind, value = self._replies.get()
        if kind == "error":
            raise value
        return value

    def _run(self, sim: Simulator) -> None:
        try:
            sim.run()
        except BaseException as exc:  # surface in the driver thread
            self._error = exc
            self._replies.put(("error", RuntimeError(f"RTL simulation failed: {exc!r}")))

    async def _tick(self, ctx) -> None:
        # Sample m_axis before the edge: a beat transfers at an edge where
        # tvalid and tready are both high, and tready is always high here.
        if ctx.get(self.dut.m_axis_tvalid) and ctx.get(self.dut.m_axis_tready):
            self._out.append(ctx.get(self.dut.m_axis_tdata))
            self.beats_out += 1
        popped = (
            self._dram_edge(ctx, self.cycles) if self.external and self.domain == "sync" else False
        )
        await ctx.tick(self.domain)
        if popped:
            self._dram_q.popleft()
        self.cycles += 1

    def _dram_edge(self, ctx, now: int) -> bool:
        """Drive the DRAM side of the weight port for the coming clock edge;
        True if a response transfers at it."""
        dut = self.dut
        ready = now - self._dram_last_accept >= self.dram_interval
        ctx.set(dut.w_req_ready, int(ready))
        if self.dram_dead:  # requests vanish; nothing answers
            self._dram_q.clear()
            ctx.set(dut.w_resp_valid, 0)
            return False
        if ready and ctx.get(dut.w_req_valid):
            addr = int(ctx.get(dut.w_req_addr))
            self._dram_q.append((now + self.dram_latency, self.dram.get(addr, 0)))
            self._dram_last_accept = now
            self.dram_reads += 1
        if self._dram_q and self._dram_q[0][0] <= now:
            ctx.set(dut.w_resp_valid, 1)
            ctx.set(dut.w_resp_data, self._dram_q[0][1])
            return True
        ctx.set(dut.w_resp_valid, 0)
        return False

    async def _dram_core(self, ctx) -> None:
        """The DRAM model on the card top's core clock (latency in core cycles)."""
        now = 0
        while True:
            popped = self._dram_edge(ctx, now)
            await ctx.tick("core")
            if popped:
                self._dram_q.popleft()
            now += 1

    async def _bench(self, ctx) -> None:
        dut = self.dut
        ctx.set(dut.m_axis_tready, int(not self.hold_results))
        while True:
            req = self._requests.get()  # blocking: the clock stops between calls
            if req is _STOP:
                return
            try:
                kind = req[0]
                if kind == "write":
                    await self._axi_write(ctx, req[1], req[2])
                    self._replies.put(("ok", None))
                elif kind == "read":
                    self._replies.put(("ok", await self._axi_read(ctx, req[1])))
                elif kind == "stream":
                    await self._stream(ctx, req[1], *req[2:])
                    self._replies.put(("ok", None))
                elif kind == "drain":
                    for _ in range(req[1]):
                        await self._tick(ctx)
                    dropped = len(self._out)
                    self._out.clear()
                    self._replies.put(("ok", dropped))
                elif kind == "load":
                    await self._load(ctx, req[1])
                    self._replies.put(("ok", None))
                elif kind == "results":
                    self._replies.put(("ok", await self._collect(ctx, req[1])))
                elif kind == "seq_write":
                    await self._seq_write(ctx, req[1], req[2])
                    self._replies.put(("ok", None))
                elif kind == "seq_read":
                    self._replies.put(("ok", await self._seq_read(ctx, req[1])))
                elif kind == "seq_run":
                    self._replies.put(("ok", await self._seq_run(ctx, req[1], req[2])))
                elif kind == "seq_perf":
                    perf = {
                        "run": int(ctx.get(dut.seq_perf_run)),
                        "lin": int(ctx.get(dut.seq_perf_lin)),
                        "pc": int(ctx.get(dut.seq_perf_pc)),
                    }
                    self._replies.put(("ok", perf))
                else:
                    raise ValueError(f"unknown request {kind!r}")
            except Exception as exc:  # report, keep the simulation alive
                self._replies.put(("error", exc))

    async def _wait(self, ctx, cond, what: str) -> None:
        for _ in range(self.max_wait_cycles):
            if cond():
                return
            await self._tick(ctx)
        raise TimeoutError(f"RTL did not {what} within {self.max_wait_cycles} cycles")

    async def _axi_write(self, ctx, addr: int, data: int) -> None:
        dut = self.dut
        ctx.set(dut.s_axi_awaddr, addr)
        ctx.set(dut.s_axi_awvalid, 1)
        ctx.set(dut.s_axi_wdata, data)
        ctx.set(dut.s_axi_wstrb, 0xF)
        ctx.set(dut.s_axi_wvalid, 1)
        ctx.set(dut.s_axi_bready, 1)
        await self._wait(
            ctx,
            lambda: ctx.get(dut.s_axi_awready) and ctx.get(dut.s_axi_wready),
            "accept an AXI-Lite write",
        )
        await self._tick(ctx)
        ctx.set(dut.s_axi_awvalid, 0)
        ctx.set(dut.s_axi_wvalid, 0)
        await self._wait(ctx, lambda: ctx.get(dut.s_axi_bvalid), "return a write response")
        await self._tick(ctx)
        ctx.set(dut.s_axi_bready, 0)

    async def _axi_read(self, ctx, addr: int) -> int:
        dut = self.dut
        ctx.set(dut.s_axi_araddr, addr)
        ctx.set(dut.s_axi_arvalid, 1)
        ctx.set(dut.s_axi_rready, 1)
        await self._wait(ctx, lambda: ctx.get(dut.s_axi_arready), "accept an AXI-Lite read")
        await self._tick(ctx)
        ctx.set(dut.s_axi_arvalid, 0)
        await self._wait(ctx, lambda: ctx.get(dut.s_axi_rvalid), "return read data")
        value = int(ctx.get(dut.s_axi_rdata))
        await self._tick(ctx)
        ctx.set(dut.s_axi_rready, 0)
        return value

    async def _stream(self, ctx, beats: list[int], last: bool = True) -> None:
        """``last``: tlast on the final beat (False: a stream cut off, as by a host whose
        DMA stopped part way)."""
        dut = self.dut
        if self.wide_x:
            await self._stream_wide(ctx, beats, last)
            return
        try:
            for i, beat in enumerate(beats):
                ctx.set(dut.s_axis_tdata, beat)
                ctx.set(dut.s_axis_tvalid, 1)
                ctx.set(dut.s_axis_tlast, int(last and i == len(beats) - 1))
                # The beat transfers at the first edge where tready is high.
                for _ in range(self.max_wait_cycles):
                    ready = ctx.get(dut.s_axis_tready)
                    await self._tick(ctx)
                    if ready:
                        break
                else:
                    raise TimeoutError(f"s_axis stalled at beat {i}/{len(beats)}")
                self.beats_in += 1
        finally:
            # a stalled stream is given up: the host stops offering its beat
            ctx.set(dut.s_axis_tvalid, 0)
            ctx.set(dut.s_axis_tlast, 0)

    async def _stream_wide(self, ctx, beats: list[int], last: bool) -> None:
        """The token-interleaved beats B at a time on x_axis (an input's B activations)."""
        dut = self.dut
        B = dut.batch  # noqa: N806
        if len(beats) % B:
            raise ValueError(f"{len(beats)} beats are not whole inputs of {B} tokens")
        groups = [beats[i : i + B] for i in range(0, len(beats), B)]
        ctx.set(dut.x_axis_sel, 1)
        try:
            for i, g in enumerate(groups):
                ctx.set(
                    dut.x_axis_tdata, sum((b & 0xFFFFFFFF) << (32 * t) for t, b in enumerate(g))
                )
                ctx.set(dut.x_axis_tvalid, 1)
                ctx.set(dut.x_axis_tlast, int(last and i == len(groups) - 1))
                for _ in range(self.max_wait_cycles):
                    ready = ctx.get(dut.x_axis_tready)
                    await self._tick(ctx)
                    if ready:
                        break
                else:
                    raise TimeoutError(f"x_axis stalled at beat {i}/{len(groups)}")
                self.beats_in += 1
        finally:
            ctx.set(dut.x_axis_tvalid, 0)
            ctx.set(dut.x_axis_tlast, 0)
            ctx.set(dut.x_axis_sel, 0)

    async def _load(self, ctx, words: list[int]) -> None:
        dut = self.dut
        for i, w in enumerate(words):
            ctx.set(dut.s_axis_load_tdata, w)
            ctx.set(dut.s_axis_load_tvalid, 1)
            # always ready on the resident top; a card top's CDC FIFO can fill
            for _ in range(self.max_wait_cycles):
                ready = ctx.get(dut.s_axis_load_tready)
                await self._tick(ctx)
                if ready:
                    break
            else:
                raise TimeoutError(f"s_axis_load stalled at word {i}/{len(words)}")
        ctx.set(dut.s_axis_load_tvalid, 0)

    async def _seq_write(self, ctx, port: str, entries) -> None:
        dut = self.dut
        if port.startswith("t"):
            we, addr, data = dut.t_we, dut.t_addr, dut.t_data
            ctx.set(dut.t_sel, int(port[1:]))
        else:
            data_name = {"host": "seq_host_wdata"}.get(port, f"seq_{port}_data")
            we, addr = getattr(dut, f"seq_{port}_we"), getattr(dut, f"seq_{port}_addr")
            data = getattr(dut, data_name)
        for a, v in entries:
            ctx.set(we, 1)
            ctx.set(addr, a)
            ctx.set(data, v)
            await self._tick(ctx)
        ctx.set(we, 0)

    async def _seq_read(self, ctx, addrs) -> list:
        out = []
        for a in addrs:
            ctx.set(self.dut.seq_host_addr, a)
            await self._tick(ctx)
            out.append(int(ctx.get(self.dut.seq_host_rdata)))
        return out

    async def _seq_run(self, ctx, pos: int, max_cycles: int) -> int:
        dut = self.dut
        ctx.set(dut.seq_pos, pos)
        ctx.set(dut.seq_start, 1)
        await self._tick(ctx)
        ctx.set(dut.seq_start, 0)
        for n in range(1, max_cycles):
            if ctx.get(dut.seq_done):
                await self._tick(ctx)
                return n
            await self._tick(ctx)
        raise TimeoutError(f"the layer sequencer did not finish within {max_cycles} cycles")

    async def _collect(self, ctx, n: int) -> list[int]:
        ctx.set(self.dut.m_axis_tready, 1)
        try:
            await self._wait(ctx, lambda: len(self._out) >= n, f"produce {n} output beats")
        finally:
            ctx.set(self.dut.m_axis_tready, int(not self.hold_results))
        return [self._out.popleft() for _ in range(n)]


class RtlDmaTransport:
    """``railnet.runtime.card_dma.DmaTransport`` over the RTL simulation: the bytes a DMA
    engine would carry, turned into the card's beats with the card's own port widths.

    Activation beats are ``len(s_axis_tdata)`` bits, load words ``len(s_axis_load_tdata)``,
    card-memory words ``word_w`` and results ``len(m_axis_tdata)`` -- read off the RTL, not
    from the driver, so a driver that packs bytes differently from the card fails here.
    """

    def __init__(self, rtl: RtlSimBridge):
        from railnet.runtime.card_dma import stride_bytes

        self.rtl = rtl
        # the simulation's wall-clock patience, handed to the driver by CardDmaBridge
        self.default_timeout = rtl.default_timeout
        dut = rtl.dut
        self._beat = len(dut.s_axis_tdata) // 8
        self._result = -(-len(dut.m_axis_tdata) // 8)
        self._load_bits = len(dut.s_axis_load_tdata) if hasattr(dut, "s_axis_load_tdata") else None
        self._word_bits = getattr(dut, "word_w", None)
        self._stride = stride_bytes

    def mmio_write(self, offset: int, value: int) -> None:
        self.rtl.write_csr(offset, value)

    def mmio_read(self, offset: int) -> int:
        return self.rtl.read_csr(offset)

    def _split(self, data: bytes, n: int, bits: int) -> list:
        if len(data) % n:
            raise ValueError(f"{len(data)} bytes is not a whole number of {n}-byte words")
        return [
            int.from_bytes(data[i : i + n], "little") & ((1 << bits) - 1)
            for i in range(0, len(data), n)
        ]

    def h2c(self, channel: int, data: bytes, timeout: float | None = None) -> None:
        if channel == 0:
            self.rtl._call("stream", self._split(data, self._beat, 8 * self._beat))
        elif channel == 1 and self._load_bits:
            words = self._split(data, self._stride(self._load_bits), self._load_bits)
            self.rtl._call("load", words)
            self.rtl.words_loaded += len(words)
        else:
            raise ValueError(f"this card has no H2C channel {channel}")

    def c2h_drain(self, channel: int = 0) -> int:
        """Drop the result words the card has sent and the host has not read (after an
        abort); returns how many."""
        return self.rtl.drain_results()

    def c2h(self, channel: int, nbytes: int, timeout: float | None = None) -> bytes:
        if channel != 0 or nbytes % self._result:
            raise ValueError(
                f"C2H channel {channel}, {nbytes} bytes: results are {self._result}-byte words"
            )
        words = self.rtl._call("results", nbytes // self._result)
        mask = (1 << (8 * self._result)) - 1
        return b"".join((int(w) & mask).to_bytes(self._result, "little") for w in words)

    def card_mem_write(self, byte_addr: int, data: bytes) -> None:
        if not self.rtl.external or not self._word_bits:
            raise RuntimeError("this card has no external card memory")
        n = self._stride(self._word_bits)
        if byte_addr % n:
            raise ValueError(f"card-memory write at byte {byte_addr} is not {n}-byte aligned")
        for i, w in enumerate(self._split(data, n, self._word_bits)):
            self.rtl.dram[byte_addr // n + i] = w
        self.rtl.words_loaded += len(data) // n

    def close(self) -> None:
        self.rtl.close()
