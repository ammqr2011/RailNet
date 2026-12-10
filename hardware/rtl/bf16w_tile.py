"""BF16-weight RailNet tile: exact BF16 rails, fixed-point activations.

The INT8 tile's structure with the rails left as the model's own BF16 values:

- Stage A is the INT8 tile's integer lane (StageAInt8Bram), widened: activations
  arrive as ``act_w``-bit (default 32) signed integers of one block-fixed-point
  vector (one power-of-two scale per vector, applied by the host), and each rail's
  G is an exact ``acc_w``-bit integer sum per lane. No float adder sits in the
  per-input loop, and integer addition is exact, so the lanes need no ordering
  contract. ``lanes`` is 3 or 4 (route terms per weight; codebook words are
  ``term_width(rails)`` bits per term: 9 up to 128 rails, 10 up to 256).
- Stage B walks the rails once per output, s = G0 + G1 + ... (exact), in one of two
  ways (``stage_b``):

  ``"exact"`` (default): each BF16 rail is its signed 8-bit significand and a
  shift from the layer's smallest rail exponent (``rail_exp_base``); s times the
  significand, shifted, is added into a wide integer accumulator. The sum is
  exact; converting it to float32 (round to nearest even) is the only rounding.
  The host multiplies by 2^(rail_exp_base - 134) and the activations' scale, both
  powers of two. ``range_error`` flags a rail more than ``shift_max`` binades
  above the base (the compiler checks this per layer; Gemma3 1B needs at most 36).

  ``"float"``: s converted to float32, times the rail with the float32
  multiplier, added into a float32 accumulator in rail order.

Golden models: ``exact_tile_row`` and ``fixed_tile_row`` in
``railnet/runtime/bf16_tile_model.py``. Why this datapath:
research/bf16_datapath_study.py measured on Gemma3 1B (317,952 outputs of 21
real layers) how many outputs land on different BF16 bits than the exact CPU
result: BF16 activations 39% (any BF16-input accelerator, dense ones included),
24-bit block-fixed activations 0.11%, 32-bit 0.018% with a float32 Stage B.
"""

from amaranth import Cat, ClockSignal, Const, Instance, Module, Mux, Signal, signed, unsigned
from amaranth.lib import wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.fp32 import Bf16ToFp32, CombFp32Adder, Fp32Multiplier
from hardware.rtl.int8_tile import CODEBOOK_DEPTH, StageAInt8Bram
from hardware.rtl.synth_attrs import LOCAL_COPY

RAILS_DEFAULT = 256  # the compiler's default (railnet/compiler/compiler.py: DEFAULT_RAILS)
ACT_W = 32
ACC_W = 48  # 32-bit activations summed over up to 2^15 inputs, with margin
# What a card builds (RailNetGrid / RailNetTop / ResidentWeightTop acc_w): 44 bits hold every
# rail sum of every compiled tensor of the 11 campaign models (results/accumulator_width.json,
# CLM-118); the card reports its width and the driver refuses a layer that needs more.
CARD_ACC_W = 44
SHIFT_MAX = 47  # rail exponent range the exact Stage B covers (Gemma3 1B: at most 36)


def term_width(rails: int) -> int:
    """Bits per route term in a codebook word: rail index, sign, active.

    9 (the INT8 tile's layout: rail[0:7] | negative[7] | active[8]) up to 128
    rails; wider rail fields beyond -- 7 of Gemma3 1B's 182 linears use 128-192."""
    return max(9, max(1, (rails - 1).bit_length()) + 2)


def _lzc(m: Module, value, width: int):
    """Leading-zero count of ``value`` (``width`` bits), as a log-depth tree.

    Returns a signal holding ``width`` when value is zero."""
    size = 1
    while size < width:
        size *= 2
    padded = Signal(size)
    m.d.comb += padded.eq(Cat(Const(0, size - width), value) if size > width else value)

    def count(bits, n):  # -> (all_zero, leading zeros of a non-zero value) for n = 2^k bits
        if n == 1:
            return ~bits[0], Const(0, 1)
        half = n // 2
        z_hi, c_hi = count(bits[half:n], half)
        z_lo, c_lo = count(bits[0:half], half)
        c = Signal(range(n))
        m.d.comb += c.eq(Mux(z_hi, half + c_lo, c_hi))
        z = Signal()
        m.d.comb += z.eq(z_hi & z_lo)
        return z, c

    zero, c = count(padded, size)
    lz = Signal(range(width + 1))
    m.d.comb += lz.eq(Mux(zero, width, c))  # the padding sits below the value: no offset
    return lz


def _round_to_f32(m: Module, neg, mag, lz, width: int):
    """float32 bits of +/-mag given its leading-zero count (round to nearest even)."""
    norm = Signal(width)  # leading one at bit width-1
    m.d.comb += norm.eq(mag << lz)
    exp_base = Signal(9)
    m.d.comb += exp_base.eq(127 + (width - 1) - lz)
    return _pack_f32(m, neg, norm, exp_base, lz == width, width)


def _pack_f32(m: Module, neg, norm, exp_base, zero, width: int):
    """float32 bits from a normalized magnitude (leading one at bit width-1), the exponent
    before rounding and a zero flag: round to nearest even, carry into the exponent."""
    if width > 24:
        kept = norm[width - 24 : width]
        guard = norm[width - 25]
        sticky = norm[0 : width - 25].any() if width > 25 else 0
    else:  # narrow inputs convert exactly
        kept = norm if width == 24 else (norm << (24 - width))[0:24]
        guard = 0
        sticky = 0
    rounded = Signal(25)
    m.d.comb += rounded.eq(kept + (guard & (sticky | kept[0])))
    exp = Signal(9)
    m.d.comb += exp.eq(exp_base + rounded[24])
    f = Signal(32)
    m.d.comb += f.eq(Mux(zero, 0, Cat(Mux(rounded[24], 0, rounded[0:23]), exp[0:8], neg)))
    return f


class IntToFp32(wiring.Component):
    """Signed integer -> float32 bits, round to nearest even (combinational).

    The magnitude is normalized with a leading-zero count and a left shift; the
    top 24 bits are kept and rounded with the next bit and the OR of the rest.
    Inputs up to 128 bits convert without overflow (2^127 < float32 max).
    """

    def __init__(self, width: int):
        self.width = width
        super().__init__({"i": In(signed(width)), "f": Out(unsigned(32))})

    def elaborate(self, platform):
        m = Module()
        w = self.width
        neg = self.i[w - 1]
        mag = Signal(w)
        m.d.comb += mag.eq(Mux(neg, -self.i, self.i))
        m.d.comb += self.f.eq(_round_to_f32(m, neg, mag, _lzc(m, mag, w), w))
        return m


def _abs_prefix(m: Module, value, width: int):
    """|value| of a ``width``-bit two's-complement value in log depth: -x's bit k is x[k]
    XOR (x[0] | ... | x[k-1]), so the magnitude needs only a prefix OR of the bits below
    each one -- here a Sklansky tree, log2(width) levels -- not the ripple of -x's carry
    (the exact tile's slow-corner critical path in sky130 ran through 20 OR gates of it)."""
    bits = [value[k] for k in range(width)]
    pre = list(bits)  # pre[k] = x[0] | ... | x[k], built level by level
    span = 1
    while span < width:
        nxt = list(pre)
        for k in range(width):
            if (k // span) % 2 == 1:
                nxt[k] = pre[k] | pre[(k // span) * span - 1]
        pre = nxt
        span *= 2
    neg = value[width - 1]
    out = Signal(width)
    m.d.comb += out.eq(Cat(bits[0], *(bits[k] ^ (neg & pre[k - 1]) for k in range(1, width))))
    return out


class IntToFp32Pipe(wiring.Component):
    """IntToFp32 in four registered steps (magnitude, leading-zero count, normalize,
    round + pack) for wide inputs: 4 cycles from valid_in to valid_out. Normalize and
    round were one step until the exact card's critical path on ECP5 and Artix-7 alike
    ran through a 118-bit shift, the sticky OR below it and the rounding carry; the
    magnitude is a log-depth prefix OR (_abs_prefix) since it ran through -x's ripple."""

    def __init__(self, width: int):
        self.width = width
        super().__init__(
            {"i": In(signed(width)), "valid_in": In(1), "f": Out(unsigned(32)), "valid_out": Out(1)}
        )

    def elaborate(self, platform):
        m = Module()
        w = self.width
        neg1, mag1, v1 = Signal(), Signal(w), Signal()
        m.d.sync += [
            neg1.eq(self.i[w - 1]),
            mag1.eq(_abs_prefix(m, self.i, w)),
            v1.eq(self.valid_in),
        ]
        neg2, mag2, lz2, v2 = Signal(), Signal(w), Signal(range(w + 1)), Signal()
        m.d.sync += [neg2.eq(neg1), mag2.eq(mag1), lz2.eq(_lzc(m, mag1, w)), v2.eq(v1)]
        neg3, norm3, exp3, zero3, v3 = Signal(), Signal(w), Signal(9), Signal(), Signal()
        m.d.sync += [
            neg3.eq(neg2),
            norm3.eq(mag2 << lz2),
            exp3.eq(127 + (w - 1) - lz2),
            zero3.eq(lz2 == w),
            v3.eq(v2),
        ]
        m.d.sync += [self.f.eq(_pack_f32(m, neg3, norm3, exp3, zero3, w)), self.valid_out.eq(v3)]
        return m


def _rail_group_memory(m: Module, name: str, depth: int, entries: int, rate: int):
    """The rails (16 bits each, ``depth`` entries: the two banks' rails) as n = max(entries,
    rate) memories interleaved by the entry's low bits: written ``entries`` a cycle as
    ``_wide_codebook`` is, read ``rate`` consecutive entries a cycle. Returns (write,
    read_group): ``write(en, word_addr, data, mask)`` writes slot k of ``data`` to entry
    ``word_addr * entries + k`` where ``mask[k]``; ``read_group(g, tag)`` returns entries
    ``g * rate ... g * rate + rate - 1`` (16 bits each, in order) a cycle later."""
    n = max(entries, rate)
    bank_depth = max(1, depth // n)
    mems = []
    for b in range(n):
        mem = Memory(shape=unsigned(16), depth=bank_depth, init=[0] * bank_depth)
        m.submodules[f"{name}{b}" if n > 1 else name] = mem
        mems.append(mem)
    writes = [mem.write_port() for mem in mems]
    wsh = (n // entries - 1).bit_length()  # words of ``entries`` a memory row holds: 2^wsh

    def write(en, word_addr, data, mask):
        for b, wr in enumerate(writes):
            k = b % entries  # the slot memory b takes, from words whose low bits say b // entries
            row_ok = (word_addr[:wsh] == b // entries) if wsh else Const(1, 1)
            m.d.comb += [
                wr.en.eq(en & mask[k] & row_ok),
                wr.addr.eq(word_addr[wsh:]),
                wr.data.eq(data[k * 16 : (k + 1) * 16]),
            ]

    def read_group(g, tag: str):
        gsh = (n // rate - 1).bit_length()  # groups of ``rate`` a memory row holds: 2^gsh
        ports = []
        for mem in mems:
            rd = mem.read_port(domain="sync")
            m.d.comb += rd.addr.eq(g[gsh:])
            ports.append(rd.data)
        if gsh == 0:
            return Cat(*ports)
        sel = Signal(gsh, name=f"{name}_{tag}_sel")
        m.d.sync += sel.eq(g[:gsh])
        data = Signal(16 * rate, name=f"{name}_{tag}_data")
        with m.Switch(sel):
            for c in range(n // rate):
                with m.Case(c):
                    m.d.comb += data.eq(Cat(*ports[c * rate : (c + 1) * rate]))
        return data

    return write, read_group


def _wide_codebook(m: Module, name: str, width: int, depth: int, entries: int):
    """A codebook (or rail) memory that takes ``entries`` writes a cycle: ``entries`` banks
    interleaved by the low address bits, each ``depth / entries`` deep. Returns
    (write, read) helpers: ``write(en, word_addr, data, mask)`` writes slot k of ``data``
    (``entries`` x ``width`` bits) to entry ``word_addr * entries + k`` where ``mask[k]``;
    ``read(addr, tag)`` returns the data of entry ``addr`` a cycle later (a registered read
    of every bank, the bank picked by the registered low bits). With one entry a cycle it
    is the plain memory."""
    sel_w = (entries - 1).bit_length()
    bank_depth = max(1, depth // entries)
    banks = []
    for b in range(entries):
        mem = Memory(shape=unsigned(width), depth=bank_depth, init=[0] * bank_depth)
        m.submodules[f"{name}{b}" if entries > 1 else name] = mem
        banks.append(mem)
    writes = [mem.write_port() for mem in banks]

    def write(en, word_addr, data, mask):
        for b, wr in enumerate(writes):
            m.d.comb += [
                wr.en.eq(en & mask[b]),
                wr.addr.eq(word_addr),
                wr.data.eq(data[b * width : (b + 1) * width]),
            ]

    def read(addr, tag: str, transparent: bool = False, en=None):
        """``transparent``: the read returns what a write to its address in the same
        cycle writes (the bank's own write port). ``en``: the read's enable (the data keeps
        its last value while it is 0) -- a memory read only when its data is used."""
        ports = []
        for b, mem in enumerate(banks):
            rd = mem.read_port(domain="sync", transparent_for=(writes[b],) if transparent else ())
            m.d.comb += rd.addr.eq(addr[sel_w:])
            if en is not None:
                m.d.comb += rd.en.eq(en)
            ports.append(rd.data)
        if entries == 1:
            return ports[0]
        sel = Signal(sel_w, name=f"{name}_{tag}_sel")
        if en is not None:
            with m.If(en):
                m.d.sync += sel.eq(addr[:sel_w])
        else:
            m.d.sync += sel.eq(addr[:sel_w])
        data = Signal(width, name=f"{name}_{tag}_data")
        with m.Switch(sel):
            for b, d in enumerate(ports):
                with m.Case(b):
                    m.d.comb += data.eq(d)
        return data

    return write, read


def _split_entries(data, tw: int, n: int):
    """``n`` three-term codebook entries (``3 tw`` bits each) -> (their first two terms,
    ``n`` x ``2 tw`` bits; their third terms, ``n`` x ``tw`` bits; each third term's active
    bit): the two-term layout's codebook words and side-table words."""
    two = Cat(*(data[k * 3 * tw : k * 3 * tw + 2 * tw] for k in range(n)))
    third = Cat(*(data[k * 3 * tw + 2 * tw : (k + 1) * 3 * tw] for k in range(n)))
    act3 = [data[(k + 1) * 3 * tw - 1] for k in range(n)]
    return two, third, act3


class _SideBlocks:
    """Where a two-term codebook's three-term routes are, learnt from the programming writes
    (no register to set), and the side-table slot of each.

    The driver writes a layer's codebook in address order from entry 0 as three blocks
    (railnet/runtime/pcie.py, ``_side_layout``): a start block of three-term routes, the
    routes without a third term, an end block of three-term routes -- each block whole
    program words (padded with spare entries), nothing after the end block. The start
    block is the layer's three-term routes among its 2^route_code_short most frequent (the
    coded stream's short addresses, so they keep them), the end block the rest. So:

    * ``m1``, the start block's length: the first entry written without a third term
      (all of the layer while there is none);
    * ``base``, the end block's first entry: one past the last entry without a third term.

    Start-block entry e has side slot e, end-block entry e slot e - (base - m1): the two
    blocks fill the side table's first m1 + (end block) slots. ``word`` is a write's word
    address (entries ``word * n + k``, k the slots of ``mask``), ``act3`` the entries'
    third terms' active bits; a write of word 0 starts a layer."""

    def __init__(self, m: Module, name: str, en, word, mask, act3, sel_w: int, width: int):
        top = (1 << width) - 1
        self.m1 = Signal(width, init=top, name=f"{name}_m1")
        self.base = Signal(width, name=f"{name}_base")
        seen = Signal(name=f"{name}_seen")  # an entry without a third term was written
        first = Signal(name=f"{name}_first")
        m.d.comb += first.eq((word == 0) & mask.any())
        seen_in = Mux(first, 0, seen)
        m1_in = Mux(first, top, self.m1)
        base_in = Mux(first, 0, self.base)
        s_, m1_, base_ = seen_in, m1_in, base_in
        for k in range(len(act3)):
            entry = Cat(Const(k, sel_w), word) if sel_w else word
            two = mask[k] & ~act3[k]
            m1_ = Mux(two & ~s_, entry, m1_)
            s_ = s_ | two
            base_ = Mux(two, entry + 1, base_)
        with m.If(en):
            m.d.sync += [seen.eq(s_), self.m1.eq(m1_), self.base.eq(base_)]
        # the write's side-table word: a start-block word's own, an end-block word's less
        # (base - m1) / n (the driver keeps both blocks whole words)
        self.write_word = Signal(len(word), name=f"{name}_wword")
        m.d.comb += self.write_word.eq(Mux(seen_in, word - ((base_in - m1_in) >> sel_w), word))


def _side_read(m: Module, name: str, rid, valid, m1, base):
    """(whether route id ``rid`` has a third term, its side-table slot) for a codebook
    whose blocks are ``m1`` / ``base`` (_SideBlocks)."""
    start = Signal(name=f"{name}_start")
    end = Signal(name=f"{name}_end")
    m.d.comb += [start.eq(rid < m1), end.eq((rid >= base) & ~start)]
    has3 = Signal(name=f"{name}_has3")
    m.d.comb += has3.eq(valid & (start | end))
    slot = Signal(len(rid), name=f"{name}_slot")
    m.d.comb += slot.eq(Mux(start, rid, rid - (base - m1)))
    return has3, slot


def side_entries_ok(side: int, depth: int, lanes: int, prog_entries: int = 1) -> None:
    """Check a two-term layout's side table (``side`` entries; 0: three-term words)."""
    if not side:
        return
    if lanes != 3:
        raise ValueError("the two-term codebook layout is for three-term routes (lanes = 3)")
    if side & (side - 1) or side < prog_entries or side >= depth:
        raise ValueError(
            "cb_side must be a power of two, at least prog_entries and below the codebook depth"
        )


class RouteDecoderN(wiring.Component):
    """Route id -> ``lanes`` parallel (rail, sign, valid) terms; one cycle of latency.

    The INT8 tile's RouteDecoderInt8 with the lane count and term width as
    parameters: codebook words are ``term_width(rails)`` bits per term (rail |
    negative | active, from the low bits up), read through a registered port so
    the codebook maps to block RAM. Two banks, as in the INT8 tile.

    ``prog_entries`` > 1: programming writes that many entries a cycle (``prog_data``
    holds them, ``prog_addr`` is the word -- entry / prog_entries -- and ``prog_mask``
    picks the slots written); the codebook is that many memories interleaved by the
    entry's low bits (_wide_codebook).

    ``side`` = S > 0 (lanes = 3): the two-term layout. Codebook words hold a route's first
    two terms; the third terms sit in a side table of S entries. A layer's three-term
    routes are a block at the start of its codebook and one at its end (_SideBlocks: at
    most S entries together), whose bounds the decoder learns while it is programmed: a
    route id in either block reads its third term from its slot, read only then. The
    programming words are the three-term entries as before. 0.3-3.4 % of a 256-rail
    compile's weights have a third term (16-24 % at 128 rails), so a weight reads two
    thirds of the codebook's width plus, sometimes, a side word.
    """

    def __init__(
        self,
        rails: int,
        depth: int,
        lanes: int,
        banks: int = 2,
        prog_entries: int = 1,
        side: int = 0,
    ):
        if banks not in (1, 2):
            raise ValueError("banks must be 1 or 2")
        if prog_entries < 1 or prog_entries & (prog_entries - 1):
            raise ValueError("prog_entries must be a power of two")
        side_entries_ok(side, depth, lanes, prog_entries)
        self.rails, self.depth, self.lanes, self.banks = rails, depth, lanes, banks
        self.prog_entries, self.side = prog_entries, side
        self.ridx_w = max(1, (rails - 1).bit_length())
        self.term_w = term_width(rails)
        ports = {
            "route_id": In(16),
            "valid_in": In(1),
            "prog_en": In(1),
            "prog_addr": In(16),
            "prog_data": In(self.term_w * lanes * prog_entries),
            "prog_mask": In(prog_entries, init=(1 << prog_entries) - 1),
            "active_bank": In(1),
            "prog_bank": In(1),
        }
        for k in range(lanes):
            ports |= {f"t{k}_rail": Out(self.ridx_w), f"t{k}_sign": Out(1), f"t{k}_valid": Out(1)}
        super().__init__(ports)

    def elaborate(self, platform):
        m = Module()
        cb_addr_w = max(1, (self.depth - 1).bit_length())
        tw = self.term_w
        # Bank bit above the address bits: a power-of-two depth per bank (see RouteDecoderInt8).
        # banks=1 drops the second bank (and the bank bit): half the block RAM, but the next
        # layer can no longer be programmed while one runs -- no auto-swap.
        cb_depth = self.banks << cb_addr_w
        n = self.prog_entries
        sel_w = (n - 1).bit_length()
        word_lanes = 2 if self.side else self.lanes  # terms a codebook word holds
        write, read = _wide_codebook(m, "cb", tw * word_lanes, cb_depth, n)
        word_w = cb_addr_w - sel_w
        prog_data = self.prog_data
        if self.side:
            prog_data, third, act3 = _split_entries(self.prog_data, tw, n)
        write(
            self.prog_en,
            Cat(self.prog_addr[:word_w], self.prog_bank)
            if self.banks == 2
            else self.prog_addr[:word_w],
            prog_data,
            self.prog_mask,
        )
        # the read address: the bank-select bits low, then the word, then the codebook bank
        rid = self.route_id[:cb_addr_w]
        rd_addr = Cat(rid[:sel_w], rid[sel_w:], self.active_bank) if self.banks == 2 else rid
        rd_data = read(rd_addr, "rd")
        v_in = Signal()
        m.d.sync += v_in.eq(self.valid_in)
        if self.side:
            s_w = (self.side - 1).bit_length()
            swrite, sread = _wide_codebook(m, "cb_side", tw, self.banks << s_w, n)
            blocks = [
                _SideBlocks(
                    m,
                    f"side{b}",
                    self.prog_en & ((self.prog_bank == b) if self.banks == 2 else 1),
                    self.prog_addr[:word_w],
                    self.prog_mask,
                    act3,
                    sel_w,
                    cb_addr_w + 1,
                )
                for b in range(self.banks)
            ]
            wword = blocks[0].write_word
            if self.banks == 2:
                wword = Mux(self.prog_bank, blocks[1].write_word, blocks[0].write_word)
            # only third terms are written: a route without one never reads the table
            smask = Cat(*(self.prog_mask[k] & act3[k] for k in range(n)))
            sword = wword[: s_w - sel_w]
            swrite(
                self.prog_en, Cat(sword, self.prog_bank) if self.banks == 2 else sword, third, smask
            )
            if self.banks == 2:
                m1 = Mux(self.active_bank, blocks[1].m1, blocks[0].m1)
                base = Mux(self.active_bank, blocks[1].base, blocks[0].base)
            else:
                m1, base = blocks[0].m1, blocks[0].base
            has3, slot = _side_read(m, "side", rid, self.valid_in, m1, base)
            has3_q = Signal()
            m.d.sync += has3_q.eq(has3)
            s_addr = Cat(slot[:s_w], self.active_bank) if self.banks == 2 else slot[:s_w]
            rd_data = Cat(rd_data, sread(s_addr, "rd", en=has3))
        for k in range(self.lanes):
            valid = rd_data[tw * k + tw - 1] & v_in
            if self.side and k == 2:
                valid = valid & has3_q
            m.d.comb += [
                getattr(self, f"t{k}_rail").eq(rd_data[tw * k : tw * k + self.ridx_w]),
                getattr(self, f"t{k}_sign").eq(rd_data[tw * k + tw - 2]),
                getattr(self, f"t{k}_valid").eq(valid),
            ]
        return m


class RouteDecoderPair(wiring.Component):
    """Two tiles' route decoders on one codebook: a true dual-port block RAM serves both
    tiles' reads every cycle, so a pair of tiles holds one copy of the codebook, not two.

    Port A reads tile A's route id and, when ``prog_en``, writes the codebook: one
    read/write port, its address the programming address while writing. Port B reads tile
    B's route id. The outputs are RouteDecoderN's, one set per tile (``a_t{k}_*``,
    ``b_t{k}_*``), one cycle after the route id. ``prog_entries`` > 1: that many entries
    written a cycle, as in RouteDecoderN -- each interleaved bank a true dual-port block RAM
    of its own.

    ``banks=1``: programming only while no pass runs (a write takes tile A's port).
    ``banks=2``: two codebooks, each its own dual-port memories -- the tiles read the
    ``active_bank``'s through both its ports while the other one's port A takes the next
    layer's codebook (``prog_bank``), so a codebook loads under the pass before.

    ``side`` = S > 0: RouteDecoderN's two-term layout, the side table dual-ported as the
    codebook is (its port A tile A's read or the programming write, port B tile B's read).
    """

    def __init__(
        self,
        rails: int,
        depth: int,
        lanes: int,
        prog_entries: int = 1,
        banks: int = 1,
        side: int = 0,
    ):
        if prog_entries < 1 or prog_entries & (prog_entries - 1):
            raise ValueError("prog_entries must be a power of two")
        if banks not in (1, 2):
            raise ValueError("banks must be 1 or 2")
        side_entries_ok(side, depth, lanes, prog_entries)
        self.rails, self.depth, self.lanes, self.banks = rails, depth, lanes, banks
        self.prog_entries, self.side = prog_entries, side
        self.ridx_w = max(1, (rails - 1).bit_length())
        self.term_w = term_width(rails)
        ports = {
            "route_id_a": In(16),
            "valid_in_a": In(1),
            "route_id_b": In(16),
            "valid_in_b": In(1),
            "prog_en": In(1),
            "prog_addr": In(16),
            "prog_data": In(self.term_w * lanes * prog_entries),
            "prog_mask": In(prog_entries, init=(1 << prog_entries) - 1),
            "active_bank": In(1),
            "prog_bank": In(1),
        }
        for side in "ab":
            for k in range(lanes):
                ports |= {
                    f"{side}_t{k}_rail": Out(self.ridx_w),
                    f"{side}_t{k}_sign": Out(1),
                    f"{side}_t{k}_valid": Out(1),
                }
        super().__init__(ports)

    def elaborate(self, platform):
        m = Module()
        cb_addr_w = max(1, (self.depth - 1).bit_length())
        tw = self.term_w
        cb_depth = 1 << cb_addr_w
        n = self.prog_entries
        sel_w = (n - 1).bit_length()
        word_lanes = 2 if self.side else self.lanes  # terms a codebook word holds
        prog_data = self.prog_data
        if self.side:
            prog_data, third, act3 = _split_entries(self.prog_data, tw, n)
            s_w = (self.side - 1).bit_length()
            smask = Cat(*(self.prog_mask[k] & act3[k] for k in range(n)))
            blocks = []
        rds_a, rds_b = [], []
        for b in range(self.banks):
            name = "cb" if b == 0 else f"cb_bank{b}"
            write, read = _wide_codebook(m, name, tw * word_lanes, cb_depth, n)
            # this bank's writes: all of them with one bank, else those for prog_bank
            prog = self.prog_en if self.banks == 1 else self.prog_en & (self.prog_bank == b)
            # Port A: one address for tile A's read and the programming write, so synthesis
            # makes it a single read/write port of the block RAM; port B is tile B's read.
            # (Wide: the programming address is a word, shifted up past the bank-select bits.)
            addr_a = Signal(cb_addr_w, name=f"{name}_addr_a")
            m.d.comb += addr_a.eq(
                Mux(
                    prog,
                    Cat(Const(0, sel_w), self.prog_addr[: cb_addr_w - sel_w]),
                    self.route_id_a[:cb_addr_w],
                )
            )
            write(prog, addr_a[sel_w:], prog_data, self.prog_mask)
            rds_a.append(read(addr_a, "a"))
            # Port B is transparent to the write: synthesis (yosys memory_libmap) keeps the
            # two tiles on one true dual-port block RAM only if B need not return the old
            # value when A writes its address in the same cycle -- DP16KD does not order its
            # two ports -- and adds a small bypass instead. No pass reads a bank being
            # written (one bank: the grid programs between passes; two: the other bank).
            rds_b.append(read(self.route_id_b[:cb_addr_w], "b", transparent=True))
            if self.side:
                blocks.append(
                    _SideBlocks(
                        m,
                        f"{name}_side",
                        prog,
                        self.prog_addr[: cb_addr_w - sel_w],
                        self.prog_mask,
                        act3,
                        sel_w,
                        cb_addr_w + 1,
                    )
                )
        has3_q = {}
        if self.side:
            if self.banks == 2:
                m1 = Mux(self.active_bank, blocks[1].m1, blocks[0].m1)
                base = Mux(self.active_bank, blocks[1].base, blocks[0].base)
            else:
                m1, base = blocks[0].m1, blocks[0].base
            has3, slot = {}, {}
            for sd, rid_, v_ in (
                ("a", self.route_id_a[:cb_addr_w], self.valid_in_a),
                ("b", self.route_id_b[:cb_addr_w], self.valid_in_b),
            ):
                has3[sd], slot[sd] = _side_read(m, f"side_{sd}", rid_, v_, m1, base)
            for sd in "ab":
                has3_q[sd] = Signal(name=f"has3_q_{sd}")
                m.d.sync += has3_q[sd].eq(has3[sd])
            sds_a, sds_b = [], []
            for b in range(self.banks):
                name = "cb_side" if b == 0 else f"cb_side_bank{b}"
                swrite, sread = _wide_codebook(m, name, tw, 1 << s_w, n)
                prog = self.prog_en if self.banks == 1 else self.prog_en & (self.prog_bank == b)
                saddr_a = Signal(s_w, name=f"{name}_addr_a")
                m.d.comb += saddr_a.eq(
                    Mux(
                        prog,
                        Cat(Const(0, sel_w), blocks[b].write_word[: s_w - sel_w]),
                        slot["a"][:s_w],
                    )
                )
                swrite(prog, saddr_a[sel_w:], third, smask)
                # read only for a three-term route (or while port A writes: one enable for
                # the block RAM port's read and write)
                sds_a.append(sread(saddr_a, "a", en=has3["a"] | prog))
                sds_b.append(sread(slot["b"][:s_w], "b", transparent=True, en=has3["b"]))
            if self.banks == 1:
                rd_a, rd_b = Cat(rds_a[0], sds_a[0]), Cat(rds_b[0], sds_b[0])
            else:
                act = Signal()
                m.d.sync += act.eq(self.active_bank)
                rd_a = Cat(Mux(act, rds_a[1], rds_a[0]), Mux(act, sds_a[1], sds_a[0]))
                rd_b = Cat(Mux(act, rds_b[1], rds_b[0]), Mux(act, sds_b[1], sds_b[0]))
        elif self.banks == 1:
            rd_a, rd_b = rds_a[0], rds_b[0]
        else:  # the bank the reads were issued on, a cycle ago
            act = Signal()
            m.d.sync += act.eq(self.active_bank)
            rd_a, rd_b = Mux(act, rds_a[1], rds_a[0]), Mux(act, rds_b[1], rds_b[0])
        for side, rd, valid_in in (("a", rd_a, self.valid_in_a), ("b", rd_b, self.valid_in_b)):
            v_in = Signal(name=f"v_in_{side}")
            m.d.sync += v_in.eq(valid_in)
            for k in range(self.lanes):
                valid = rd[tw * k + tw - 1] & v_in
                if self.side and k == 2:
                    valid = valid & has3_q[side]
                m.d.comb += [
                    getattr(self, f"{side}_t{k}_rail").eq(rd[tw * k : tw * k + self.ridx_w]),
                    getattr(self, f"{side}_t{k}_sign").eq(rd[tw * k + tw - 2]),
                    getattr(self, f"{side}_t{k}_valid").eq(valid),
                ]
        return m


SKY130_SRAM = "sky130_sram_1kbyte_1rw1r_32x256_8"
SKY130_SRAM_WORDS, SKY130_SRAM_BITS = 256, 32


class _Port:
    """The signals of a memory port: ``addr``, ``data`` and (a write port) ``en``."""

    def __init__(self, name: str, addr_w: int, data_w: int, write: bool):
        self.addr = Signal(addr_w, name=f"{name}_addr")
        self.data = Signal(data_w, name=f"{name}_data")
        if write:
            self.en = Signal(name=f"{name}_en")


def _accumulator_memory(m: Module, name: str, width: int, depth: int, sram: str | None):
    """A memory of ``depth`` words of ``width`` bits with one sync read port and one write
    port, as ``(read, write)`` port signals: inferred (``sram=None``), OpenRAM sky130
    macros (``"sky130"``) or their simulation model (``"model"``; see StageALaneBatched)."""
    addr_w = max(1, (depth - 1).bit_length())
    rd, wr = _Port(f"{name}_rd", addr_w, width, False), _Port(f"{name}_wr", addr_w, width, True)
    if sram == "sky130":
        # The macro registers its inputs at its clock's rising edge and drives dout after
        # the falling edge: on the tile's clock the read data would come half a cycle late
        # and the read-modify-write's adder (and Stage B behind g_data) get only the other
        # half (sky130 run s10: -3.07 ns at the slow corner, starting at a macro's dout).
        # Clocked inverted, the macro takes address and data at the tile's falling edge --
        # half a cycle after the registers that drive them -- and its read data comes just
        # after the next rising edge, a whole cycle before it is needed. Cycle for cycle
        # the same memory: written in a cycle, read the next; a word read in the cycle it
        # is written undefined (the "model" covers both).
        clk_n = Signal(name=f"{name}_clk_n")
        m.d.comb += clk_n.eq(~ClockSignal("sync"))
        for j in range((width + SKY130_SRAM_BITS - 1) // SKY130_SRAM_BITS):
            lo = j * SKY130_SRAM_BITS
            n = min(SKY130_SRAM_BITS, width - lo)
            dout = Signal(SKY130_SRAM_BITS, name=f"{name}_dout{j}")
            setattr(
                m.submodules,
                f"{name}_sram{j}",
                Instance(
                    SKY130_SRAM,
                    a_keep=1,
                    i_clk0=clk_n,
                    i_csb0=~wr.en,  # chip select, write enable: active low
                    i_web0=~wr.en,
                    i_wmask0=Const(0b1111, 4),
                    i_addr0=Cat(wr.addr, Const(0, 8 - addr_w)),
                    i_din0=Cat(wr.data[lo : lo + n], Const(0, SKY130_SRAM_BITS - n)),
                    o_dout0=Signal(SKY130_SRAM_BITS, name=f"{name}_dout0_{j}"),
                    i_clk1=clk_n,
                    i_csb1=Const(0, 1),
                    i_addr1=Cat(rd.addr, Const(0, 8 - addr_w)),
                    o_dout1=dout,
                ),
            )
            m.d.comb += rd.data[lo : lo + n].eq(dout[:n])
        return rd, wr
    mem = Memory(shape=unsigned(width), depth=depth, init=[0] * depth)
    setattr(m.submodules, name, mem)
    mrd, mwr = mem.read_port(domain="sync"), mem.write_port()
    m.d.comb += [mrd.addr.eq(rd.addr), mwr.addr.eq(wr.addr), mwr.data.eq(wr.data)]
    m.d.comb += mwr.en.eq(wr.en)
    if sram == "model":  # the macro: a word read while it is written comes back undefined
        clash = Signal(name=f"{name}_clash")
        m.d.sync += clash.eq(wr.en & (wr.addr == rd.addr))
        m.d.comb += rd.data.eq(Mux(clash, ~mrd.data, mrd.data))
    else:
        m.d.comb += rd.data.eq(mrd.data)
    return rd, wr


class StageALaneBatched(wiring.Component):
    """Stage A lane of a batched tile: ``batch`` activation vectors against one route.

    ``StageAInt8Bram`` for B tokens at once: every beat carries B activations (``x``,
    B x act_w bits, token b at bits [b * act_w, ...)) and one term (rail, sign), and the
    lane adds +/-x_b into accumulator b of that rail -- one memory word holds a rail's B
    accumulators, so the read-modify-write, forwarding, flush and read-and-clear are the
    single-token lane's, B adders wide. ``g_data`` returns a rail's B accumulators.
    ``banks=2``: as ``StageAInt8Bram``'s two banks (Stage A on a_bank, Stage B on b_bank).
    """

    def __init__(
        self,
        rails: int,
        act_w: int,
        acc_w: int,
        batch: int,
        banks: int = 1,
        write_reg: bool = False,
        sram: str | None = None,
        rate: int = 1,
        split_low: int = 0,
    ):
        if batch < 1:
            raise ValueError("a lane holds at least one token")
        # split_low = L > 0: each rail's sum in two memories -- its low L bits, read, added and
        # written every term, and its high acc_w - L bits, read, stepped by the low add's
        # carry or borrow and written only when there is one (a stage later). {high, low} is
        # the one acc_w-bit two's-complement sum bit for bit, so g_data is unchanged; a term
        # touches the high memory on 5-13 % of Gemma 3 1B's terms (an ASIC saving: 12-14 % of
        # a weight's energy in sky130, research/split_accumulator_ab.py, CLM-122). L >= act_w
        # keeps a carry to one; the high write is a stage after the low one (without
        # write_reg, Stage A is a cycle deeper).
        if split_low and not (act_w <= split_low < acc_w):
            raise ValueError("split_low must be at least act_w and below acc_w")
        if split_low and (rate != 1 or sram is not None):
            raise ValueError("split accumulators are inferred memories at one rail a cycle")
        self.split_low = split_low
        # rate = R > 1: the accumulators are R memories, rail r in memory r mod R at word
        # r // R, so Stage B reads R rails a cycle (g_addr a group of R rails, g_data their
        # R words, rail g R + j at bits [j B acc_w, ...)); Stage A's read-modify-write takes
        # the one memory its rail is in, the flush and the clears every memory at once
        if rate < 1 or rate & (rate - 1) or rails % rate or (rate > 1 and rails < 2 * rate):
            raise ValueError("rate must be a power of two dividing the rails, at most half")
        self.rate = rate
        if banks not in (1, 2):
            raise ValueError("banks must be 1 or 2")
        # sram: what holds the accumulators. None: an inferred memory (block RAM on an FPGA;
        # flip-flops in standard cells). "sky130": OpenRAM's sky130_sram_1kbyte_1rw1r_32x256_8
        # macros side by side, port 1 reading, port 0 writing -- every input registered, so
        # the read lands a cycle after its address, as the inferred memory's sync read port.
        # "model": that macro's behavior for simulation, with its one difference from the
        # inferred memory: a word read in the cycle it is written comes back undefined
        # (here: its old value inverted). The lane never uses such a read -- its forwarding
        # covers every term that follows a write to its rail -- and the tile's tests run
        # with the model to show it.
        if sram not in (None, "sky130", "model"):
            raise ValueError(f"sram must be None, 'sky130' or 'model', not {sram!r}")
        if sram is not None and rails > SKY130_SRAM_WORDS:
            raise ValueError(f"the sky130 macro holds {SKY130_SRAM_WORDS} rails")
        self.sram = sram
        self.rails, self.act_w, self.acc_w, self.batch, self.banks = (
            rails,
            act_w,
            acc_w,
            batch,
            banks,
        )
        # write_reg: the read-modify-write's new value is registered and written to the
        # memory a cycle later, so the adder and the memory's write port are not one path
        # (a lane's logic and its block RAM may sit far apart on a large card). A term's
        # read then misses the two writes before it; both are forwarded, their hits
        # compared a cycle early. Stage A is a cycle deeper (the top's drain waits for it).
        self.write_reg = write_reg
        self.ridx_w = max(1, (rails - 1).bit_length())
        self.gidx_w = max(1, (rails // rate - 1).bit_length())
        super().__init__(
            ({"a_bank": In(1), "b_bank": In(1)} if banks == 2 else {})
            | {
                "x": In(unsigned(batch * act_w)),
                "rail": In(self.ridx_w),
                "sign": In(1),
                "valid": In(1),
                "flush": In(1),
                "flushing": Out(1),
                "g_addr": In(self.gidx_w),
                "g_data": Out(unsigned(rate * batch * acc_w)),
                "clear": In(1),
            }
        )

    def elaborate(self, platform):
        m = Module()
        B, AW, CW, R = self.batch, self.act_w, self.acc_w, self.rate  # noqa: N806
        sel_w = (R - 1).bit_length()
        words = self.rails // R
        LW = self.split_low or CW  # noqa: N806 - the bits the read-modify-write keeps
        HW = CW - LW  # noqa: N806
        rds, wrs = [], []  # [bank][memory]: the accumulator bank's R memories
        hrds, hwrs = [], []  # split_low: [bank] the high parts' memory
        for k in range(self.banks):
            rk, wk = [], []
            for j in range(R):
                name = f"mem{k}" if R == 1 else f"mem{k}_{j}"
                rd, wr = _accumulator_memory(m, name, B * LW, words, self.sram)
                rk.append(rd)
                wk.append(wr)
            rds.append(rk)
            wrs.append(wk)
            if HW:
                hrd, hwr = _accumulator_memory(m, f"hmem{k}", B * HW, words, None)
                hrds.append(hrd)
                hwrs.append(hwr)
        if self.banks == 2:
            a_bank, b_bank = self.a_bank, self.b_bank
        else:
            a_bank = b_bank = Const(0, 1)

        def word_of(rail):  # a rail's word in its memory, and its memory
            return rail[sel_w:] if R > 1 else rail

        fcnt = Signal(range(words + 1))
        flushing_sig = Signal()
        m.d.comb += self.flushing.eq(flushing_sig)
        with m.If(self.flush):
            m.d.sync += [flushing_sig.eq(1), fcnt.eq(0)]
        with m.Elif(flushing_sig):
            m.d.sync += fcnt.eq(fcnt + 1)
            with m.If(fcnt == words - 1):
                m.d.sync += flushing_sig.eq(0)

        r1_rail = Signal(self.ridx_w)
        r1_sign = Signal()
        r1_x = Signal(B * AW)
        r1_valid = Signal()
        r1_valid_any = Signal()
        m.d.sync += [
            r1_valid_any.eq(self.valid),
            r1_rail.eq(self.rail),
            r1_sign.eq(self.sign),
            r1_x.eq(self.x),
            r1_valid.eq(self.valid & ~flushing_sig & ~self.flush),
        ]

        r2_written_rail = Signal(self.ridx_w)
        r2_written_data = Signal(B * LW)
        r2_written_valid = Signal()

        def bank_data(k):  # the word bank k read for the term in the read-modify-write
            if R == 1:
                return rds[k][0].data
            data = Signal(B * LW, name=f"rmw_data{k}")
            with m.Switch(r1_rail[:sel_w]):
                for j in range(R):
                    with m.Case(j):
                        m.d.comb += data.eq(rds[k][j].data)
            return data

        bram_val = bank_data(0) if self.banks == 1 else Mux(a_bank, bank_data(1), bank_data(0))
        effective_old = Signal(B * LW)
        if self.write_reg:
            # w: the value computed last cycle, written this cycle (r2_written_* below);
            # w2: the one written last cycle, which a read issued then did not see
            w2_data = Signal(B * LW)
            m.d.sync += w2_data.eq(r2_written_data)
            hit_new, hit_old = Signal(), Signal()
            m.d.sync += [
                hit_new.eq(r1_valid & (r1_rail == self.rail)),
                hit_old.eq(r2_written_valid & (r2_written_rail == self.rail)),
            ]
            m.d.comb += effective_old.eq(
                Mux(hit_new, r2_written_data, Mux(hit_old, w2_data, bram_val))
            )
        else:
            forward_hit = r2_written_valid & (r2_written_rail == r1_rail)
            m.d.comb += effective_old.eq(Mux(forward_hit, r2_written_data, bram_val))
        new_val = Signal(B * LW)
        ups, downs = [], []  # split_low: each token's carry or borrow out of its low bits
        for b in range(B):
            xb = r1_x[b * AW : (b + 1) * AW].as_signed()
            if HW:
                old = effective_old[b * LW : (b + 1) * LW]  # the low bits, unsigned
                sb = Signal(signed(LW + 2), name=f"low_sum{b}")
                up, down = Signal(name=f"up{b}"), Signal(name=f"down{b}")
                m.d.comb += [
                    sb.eq(old + Mux(r1_sign, -xb, xb)),
                    new_val[b * LW : (b + 1) * LW].eq(sb[:LW]),
                    up.eq(~sb[LW + 1] & sb[LW]),
                    down.eq(sb[LW + 1]),
                ]
                ups.append(up)
                downs.append(down)
                continue
            old = effective_old[b * CW : (b + 1) * CW].as_signed()
            nb = Signal(signed(CW), name=f"new{b}")
            m.d.comb += [nb.eq(old + Mux(r1_sign, -xb, xb)), new_val[b * CW : (b + 1) * CW].eq(nb)]
        if HW:
            # The high parts: read (at the low stage) only when some token carries or
            # borrows, stepped and written a stage later. A read issued in the cycle the
            # term before writes the same rail's high word misses that write: forwarded.
            carry = Signal()
            m.d.comb += carry.eq(r1_valid & ~flushing_sig & Cat(*ups, *downs).any())
            h2_valid, h2_rail = Signal(), Signal(self.ridx_w)
            h2_up, h2_down = Signal(B), Signal(B)
            m.d.sync += [
                h2_valid.eq(carry),
                h2_rail.eq(r1_rail),
                h2_up.eq(Cat(*ups)),
                h2_down.eq(Cat(*downs)),
            ]
            hw_valid, hw_rail, hw_data = Signal(), Signal(self.ridx_w), Signal(B * HW)
            hbram = hrds[0].data if self.banks == 1 else Mux(a_bank, hrds[1].data, hrds[0].data)
            h_old = Signal(B * HW)
            m.d.comb += h_old.eq(Mux(hw_valid & (hw_rail == h2_rail), hw_data, hbram))
            h_new = Signal(B * HW)
            for b in range(B):
                hb = Signal(signed(HW), name=f"high_new{b}")
                m.d.comb += [
                    hb.eq(h_old[b * HW : (b + 1) * HW].as_signed() + h2_up[b] - h2_down[b]),
                    h_new[b * HW : (b + 1) * HW].eq(hb),
                ]
            m.d.sync += [hw_valid.eq(h2_valid), hw_rail.eq(h2_rail), hw_data.eq(h_new)]

            def full(k):  # bank k's words as Stage B reads them: each token's {high, low}
                return Cat(
                    *(
                        Cat(
                            rds[k][0].data[b * LW : (b + 1) * LW],
                            hrds[k].data[b * HW : (b + 1) * HW],
                        )
                        for b in range(B)
                    )
                )

            group = [full(k) for k in range(self.banks)]
        else:
            group = [Cat(*(rds[k][j].data for j in range(R))) for k in range(self.banks)]
        m.d.comb += self.g_data.eq(group[0] if self.banks == 1 else Mux(b_bank, group[1], group[0]))
        with m.If(r1_valid & ~flushing_sig):
            m.d.sync += [
                r2_written_rail.eq(r1_rail),
                r2_written_data.eq(new_val),
                r2_written_valid.eq(1),
            ]
        with m.Else():
            m.d.sync += r2_written_valid.eq(0)

        # the write Stage A makes this cycle: the new value now, or (write_reg) last cycle's
        if self.write_reg:
            wr_valid, wr_rail, wr_data = r2_written_valid, r2_written_rail, r2_written_data
        else:
            wr_valid, wr_rail, wr_data = r1_valid, r1_rail, new_val
        for k in range(self.banks):
            a_owns = a_bank == k
            b_owns = b_bank == k
            # Stage B's read-and-clear: an inferred memory returns a word's old value while
            # it is cleared in the same cycle; a macro's read of it is undefined, so with a
            # macro the clear is written a cycle later, to the word read the cycle before
            if self.sram is None:
                clear_k, clear_addr = b_owns & self.clear, self.g_addr
            else:
                clear_k, clear_addr = Signal(name=f"clear{k}_d"), Signal(self.gidx_w)
                m.d.sync += [clear_k.eq(b_owns & self.clear), clear_addr.eq(self.g_addr)]
            for j in range(R):
                rd, wr = rds[k][j], wrs[k][j]
                mine = wr_rail[:sel_w] == j if R > 1 else Const(1, 1)
                # Stage A's term owns a bank's read port while it is issued or in the
                # read-modify-write stage; Stage B reads it otherwise
                m.d.comb += rd.addr.eq(
                    Mux(
                        a_owns & (~b_owns | self.valid | r1_valid_any),
                        word_of(self.rail),
                        self.g_addr,
                    )
                )
                with m.If(a_owns & flushing_sig):
                    m.d.comb += [wr.en.eq(1), wr.addr.eq(fcnt), wr.data.eq(0)]
                with m.Elif(a_owns & wr_valid & mine):
                    m.d.comb += [wr.en.eq(1), wr.addr.eq(word_of(wr_rail)), wr.data.eq(wr_data)]
                with m.Elif(clear_k):
                    m.d.comb += [wr.en.eq(1), wr.addr.eq(clear_addr), wr.data.eq(0)]
            if HW:
                hrd, hwr = hrds[k], hwrs[k]
                # the high read: Stage A's at the low stage (its rail), Stage B's otherwise
                m.d.comb += hrd.addr.eq(
                    Mux(a_owns & (~b_owns | r1_valid_any | h2_valid), r1_rail, self.g_addr)
                )
                with m.If(a_owns & flushing_sig):
                    m.d.comb += [hwr.en.eq(1), hwr.addr.eq(fcnt), hwr.data.eq(0)]
                with m.Elif(a_owns & h2_valid):
                    m.d.comb += [hwr.en.eq(1), hwr.addr.eq(h2_rail), hwr.data.eq(h_new)]
                with m.Elif(clear_k):
                    m.d.comb += [hwr.en.eq(1), hwr.addr.eq(clear_addr), hwr.data.eq(0)]
        return m


class _StageBBase(wiring.Component):
    """Ports and rail memory shared by both Stage B variants."""

    def __init__(
        self,
        rails: int,
        acc_w: int,
        lanes: int,
        extra: dict,
        external_rails: bool = False,
        batch: int = 1,
        rate: int = 1,
    ):
        self.rails, self.acc_w, self.lanes = rails, acc_w, lanes
        # rate = R > 1: R rails a cycle -- g_addr a group of R rails, each lane's g_data
        # their R words of accumulators (StageALaneBatched rate), rail_rd_data R rails
        if rate < 1 or rate & (rate - 1) or rails % rate or (rate > 1 and rails < 2 * rate):
            raise ValueError("rate must be a power of two dividing the rails, at most half")
        self.rate = rate
        self.gidx_w = max(1, (rails // rate - 1).bit_length())
        # batch = B > 1: each lane's g_data holds B accumulators per rail; Stage B walks
        # the rails once per token b and returns B results (y_out: token b at bits
        # [32 b, 32 b + 32))
        self.batch = batch
        self.ridx_w = max(1, (rails - 1).bit_length())
        # external_rails: no rail memory here; the grid reads one shared memory at this
        # stage's g_addr (every tile issues the same index at the same cycle) and returns
        # the rail on rail_rd_data a cycle later, as a synchronous read port would.
        self.external_rails = external_rails
        ports = {
            "start": In(1),
            "busy": Out(1),
            "done": Out(1),
            "g_addr": Out(self.gidx_w),
            "rail_prog_en": In(1),
            "rail_prog_addr": In(self.ridx_w),
            "rail_prog_data": In(unsigned(16)),
            "active_bank": In(1, init=0),
            "prog_bank": In(1, init=0),
            "y_out": Out(unsigned(32 * batch)),
            "g_issue": Out(1),  # g_addr is a rail being read this cycle
            # the lanes may clear what g_addr reads (the last token's walk, when batched)
            "g_clear": Out(1),
        }
        for k in range(lanes):
            ports[f"g{k}_data"] = In(
                signed(acc_w) if batch == 1 and rate == 1 else unsigned(rate * batch * acc_w)
            )
        if external_rails:
            ports["rail_rd_data"] = In(unsigned(16 * rate))
        super().__init__(ports | extra)

    def _issue(self, m):
        """Rail memory + the issue counter; returns (rail data, issued_valid, issued_last),
        the synchronous reads' results for the index issued the cycle before."""
        groups = self.rails // self.rate
        issue_idx = Signal(range(groups))
        if self.external_rails:
            rail_data = self.rail_rd_data
        elif self.rate == 1:
            rail_mem = Memory(shape=unsigned(16), depth=2 * self.rails, init=[0] * (2 * self.rails))
            m.submodules.rail_mem = rail_mem
            r_rd = rail_mem.read_port(domain="sync")
            r_wr = rail_mem.write_port()
            m.d.comb += [
                r_wr.en.eq(self.rail_prog_en),
                r_wr.addr.eq(Cat(self.rail_prog_addr[: self.ridx_w], self.prog_bank)),
                r_wr.data.eq(self.rail_prog_data),
                r_rd.addr.eq(Cat(issue_idx[: self.ridx_w], self.active_bank)),
            ]
            rail_data = r_rd.data
        else:  # R memories, rail r in memory r mod R: a group of R rails a read
            write, read_group = _rail_group_memory(m, "rail_mem", 2 * self.rails, 1, self.rate)
            write(
                self.rail_prog_en,
                Cat(self.rail_prog_addr[: self.ridx_w], self.prog_bank),
                self.rail_prog_data,
                Const(1, 1),
            )
            rail_data = read_group(Cat(issue_idx[: self.gidx_w], self.active_bank), "rd")
        self._issuing = issuing = Signal()
        last_issue = Signal()
        m.d.comb += [
            self.g_issue.eq(issuing),
            self.g_addr.eq(issue_idx[: self.gidx_w]),
            last_issue.eq(issue_idx == groups - 1),
        ]
        self._starting = starting = Signal()
        m.d.comb += starting.eq(self.start & ~self.busy)
        # batched: the rails once per token, token by token
        issue_b = Signal(range(max(2, self.batch)))
        last_b = issue_b == self.batch - 1 if self.batch > 1 else Const(1, 1)
        m.d.comb += self.g_clear.eq(issuing & last_b)
        with m.If(starting):
            m.d.sync += [issuing.eq(1), issue_idx.eq(0), issue_b.eq(0)]
        with m.Elif(issuing):
            with m.If(last_issue):
                m.d.sync += issue_idx.eq(0)
                with m.If(last_b):
                    m.d.sync += issuing.eq(0)
                with m.Else():
                    m.d.sync += issue_b.eq(issue_b + 1)
            with m.Else():
                m.d.sync += issue_idx.eq(issue_idx + 1)
        issued_valid, issued_last = Signal(), Signal()
        m.d.sync += [issued_valid.eq(issuing), issued_last.eq(issuing & last_issue)]
        # the token whose accumulators the lanes return this cycle (read a cycle ago)
        self._issued_b = issued_b = Signal.like(issue_b)
        m.d.sync += issued_b.eq(issue_b)
        # the pass's first rail: the exact Stage B loads its accumulator with that term
        # instead of clearing it at the start, so the start pulse -- routed from the top to
        # every tile -- drives a few control bits per tile, not a 118-bit register
        self._issued_first = issued_first = Signal()
        m.d.sync += issued_first.eq(issuing & (issue_idx == 0))
        return rail_data, issued_valid, issued_last

    def _g_sum(self, j: int = 0):
        """The lanes' sum for rail j of the group read (the issued token's accumulators)."""

        def g(k):
            data = getattr(self, f"g{k}_data")
            if self.batch == 1 and self.rate == 1:
                return data
            word = data[j * self.batch * self.acc_w : (j + 1) * self.batch * self.acc_w]
            if self.batch == 1:
                return word.as_signed()
            return word.word_select(self._issued_b, self.acc_w).as_signed()

        total = g(0)
        for k in range(1, self.lanes):
            total = total + g(k)
        return total


class StageBBf16w(_StageBBase):
    """Float Stage B: acc = acc + fp32(sum of lanes) * rail, rail by rail, in float32.

    T    issue rail index (G lanes and rail memory read synchronously)
    T+1  s = G0 + G1 + ... (exact integer), registered
    T+2  s -> float32 (RNE), registered with the rail as float32
    T+3  multiplier stage 1, T+4 product; accumulate on valid_out
    """

    def __init__(self, rails: int = RAILS_DEFAULT, acc_w: int = ACC_W, lanes: int = 3):
        super().__init__(rails, acc_w, lanes, {})

    def elaborate(self, platform):
        m = Module()
        sum_w = self.acc_w + 2
        rail_data, issued_valid, issued_last = self._issue(m)
        m.submodules.to_f = to_f = IntToFp32(sum_w)
        m.submodules.rail_f = rail_f = Bf16ToFp32()
        m.submodules.mult = mult = Fp32Multiplier()
        m.submodules.acc_add = acc_add = CombFp32Adder()

        s1_valid, s1_last, s1_sum, s1_rail = Signal(), Signal(), Signal(signed(sum_w)), Signal(16)
        s2_valid, s2_last, s2_f, s2_rail = Signal(), Signal(), Signal(32), Signal(32)
        m_last0, m_last1 = Signal(), Signal()
        acc, done_sig, pending = Signal(32), Signal(), Signal()
        m.d.comb += [
            self.busy.eq(self._issuing | pending | done_sig),
            self.done.eq(done_sig),
            self.y_out.eq(acc),
        ]

        m.d.sync += done_sig.eq(0)
        with m.If(self._starting):
            m.d.sync += [acc.eq(0), pending.eq(1)]
        m.d.sync += [
            s1_valid.eq(issued_valid),
            s1_last.eq(issued_last),
            s1_sum.eq(self._g_sum()),
            s1_rail.eq(rail_data),
        ]
        m.d.comb += [to_f.i.eq(s1_sum), rail_f.bf16.eq(s1_rail)]
        m.d.sync += [
            s2_valid.eq(s1_valid),
            s2_last.eq(s1_valid & s1_last),
            s2_f.eq(to_f.f),
            s2_rail.eq(rail_f.fp32),
        ]
        m.d.comb += [mult.a.eq(s2_f), mult.b.eq(s2_rail), mult.valid_in.eq(s2_valid)]
        m.d.sync += [m_last0.eq(s2_valid & s2_last), m_last1.eq(m_last0)]
        m.d.comb += [acc_add.a.eq(acc), acc_add.b.eq(mult.res), acc_add.sub.eq(0)]
        with m.If(mult.valid_out & ~self._starting):
            m.d.sync += acc.eq(acc_add.res)
            with m.If(m_last1):
                m.d.sync += [done_sig.eq(1), pending.eq(0)]
        return m


class KSplitMerge(wiring.Component):
    """A K-split row's one rounding: ``parts`` exact Stage B sums of one row's input parts
    (each a tile's ``wide_out``: integers on the layer's one scale -- the same rail base,
    the same activation scale), added (registered) and rounded to float32 once through
    ``IntToFp32Pipe``: the float32 of the whole row's exact sum, the bits one tile summing
    every input would give. ``batch`` tokens a row, one after another. 5 cycles."""

    def __init__(self, wide_w: int, parts: int, batch: int = 1):
        if parts < 2:
            raise ValueError("a K-split row has two parts or more")
        self.wide_w, self.parts, self.batch = wide_w, parts, batch
        self.sum_w = wide_w + (parts - 1).bit_length()
        super().__init__(
            {
                **{f"p{k}": In(unsigned(wide_w * batch)) for k in range(parts)},
                "valid_in": In(1),
                "f": Out(unsigned(32 * batch)),
                "valid_out": Out(1),
            }
        )

    def elaborate(self, platform):
        m = Module()
        B, W = self.batch, self.wide_w  # noqa: N806
        m.submodules.to_f = to_f = IntToFp32Pipe(self.sum_w)
        # the parts held, then each token's sum in turn into the rounding
        held = [Signal(W * B, name=f"held{k}") for k in range(self.parts)]
        tok = Signal(range(max(2, B)))
        busy = Signal()
        with m.If(self.valid_in):
            m.d.sync += [h.eq(getattr(self, f"p{k}")) for k, h in enumerate(held)]
            m.d.sync += [busy.eq(1), tok.eq(0)]
        total = Signal(signed(self.sum_w))
        m.d.comb += total.eq(sum(h.word_select(tok, W).as_signed() for h in held))
        s_sum, s_valid = Signal(signed(self.sum_w)), Signal()
        m.d.sync += [s_sum.eq(total), s_valid.eq(busy)]
        with m.If(busy & ~self.valid_in):
            m.d.sync += tok.eq(tok + 1)
            with m.If(tok == B - 1):
                m.d.sync += busy.eq(0)
        m.d.comb += [to_f.i.eq(s_sum), to_f.valid_in.eq(s_valid)]
        # the tokens' floats, in token order
        f_all, out_b = Signal(32 * B), Signal(range(max(2, B)))
        m.d.comb += [self.f.eq(f_all), self.valid_out.eq(0)]
        with m.If(to_f.valid_out):
            m.d.sync += [f_all.word_select(out_b, 32).eq(to_f.f),
                         out_b.eq(Mux(out_b == B - 1, 0, out_b + 1))]  # fmt: skip
        done = Signal()
        m.d.sync += done.eq(to_f.valid_out & (out_b == B - 1))
        m.d.comb += self.valid_out.eq(done)
        return m


def stage_b_wide_w(acc_w: int = ACC_W, rails: int = RAILS_DEFAULT, shift_max: int = SHIFT_MAX,
                   fp16_rails: bool = False) -> int:  # fmt: skip
    """The exact Stage B's accumulator width: a lane sum (acc_w + 2) times a signed
    significand, shifted by up to ``shift_max``, summed over every rail."""
    sig_w = 11 if fp16_rails else 8
    return acc_w + 2 + sig_w + 1 + shift_max + max(1, rails.bit_length())


class StageBExact(_StageBBase):
    """Exact Stage B: acc = sum_r s_r * sig_r << (e_r - rail_exp_base), in integers.

    Rails are BF16 bits; with ``fp16_rails=True`` a ``rail_fp16`` input selects, per
    layer, FP16 rails instead (5-bit exponent, 11-bit significand; the host scale is
    2^(rail_exp_base - 25) instead of 2^(rail_exp_base - 134)). Both formats are
    exact the same way: an FP16 rail is sig * 2^(e_eff - 25) as a BF16 one is
    sig * 2^(e_eff - 134). ``fp16_rails=False`` (default) builds the BF16-only
    datapath unchanged.

    T    issue rail index
    T+1  s = G0 + G1 + ... registered, with the rail decoded: +/- significand, shift
    T+2  p = s * (+/- significand) registered (the multiply alone), shift range-checked
    T+3  t = p << shift registered
    T+4  acc += t (the pass's first term loads acc: no clear at the start)
    then acc -> float32 through IntToFp32Pipe (4 cycles), and done.

    ``rate`` = R > 1: a group of R rails a cycle (the lanes' accumulators and the rails R
    memories each), T+1 to T+3 R times side by side, T+4 their R terms summed (registered)
    and T+5 acc += that sum: a walk of rails / R cycles, one cycle deeper. Integer
    addition in any order is the same sum: the result is the one-rail walk's, bit for bit.

    ``partial``: ``wide_out`` holds each token's acc as well -- the exact integer before
    its one rounding -- with ``done``: a K-split row's part, which ``KSplitMerge`` adds to
    the other parts' before rounding the row once.

    ``merge_parts`` = S > 1 (a tile of a K-split grid): ``acc_now`` is the acc as it is
    (the other parts' tiles walk the same rails in the same cycles, so theirs are final in
    the cycle this one's is), and ``merge_in`` -- the row's other parts' accs, summed by the
    grid -- is added to it, registered, before the rounding: the row's one rounding of its
    whole exact sum, a cycle later than a tile's own.
    """

    def __init__(
        self,
        rails: int = RAILS_DEFAULT,
        acc_w: int = ACC_W,
        lanes: int = 3,
        shift_max: int = SHIFT_MAX,
        fp16_rails: bool = False,
        external_rails: bool = False,
        batch: int = 1,
        rate: int = 1,
        partial: bool = False,
        merge_parts: int = 1,
    ):
        self.shift_max = shift_max
        self.shift_w = max(1, shift_max.bit_length())
        self.fp16_rails = fp16_rails
        self.partial = partial
        self.wide_w = stage_b_wide_w(acc_w, rails, shift_max, fp16_rails)
        self.merge_parts = merge_parts
        self.merge_w = self.wide_w + (merge_parts - 1).bit_length()  # S parts' sum
        extra = {"rail_exp_base": In(8), "range_error": Out(1)}
        if fp16_rails:
            extra["rail_fp16"] = In(1)
        if partial:
            extra["wide_out"] = Out(unsigned(self.wide_w * batch))
        if merge_parts > 1:
            extra["acc_now"] = Out(signed(self.wide_w))
            extra["merge_in"] = In(signed(self.merge_w))
        super().__init__(
            rails, acc_w, lanes, extra, external_rails=external_rails, batch=batch, rate=rate
        )

    def elaborate(self, platform):
        m = Module()
        R = self.rate  # noqa: N806
        sum_w = self.acc_w + 2
        sig_w = 11 if self.fp16_rails else 8  # FP16: 10 mantissa bits + hidden
        prod_w = sum_w + sig_w + 1  # times a signed (sig_w + 1)-bit significand
        term_w = prod_w + self.shift_max
        wide_w = term_w + max(1, self.rails.bit_length())  # room for summing every rail
        assert wide_w == self.wide_w
        rail_data, issued_valid, issued_last = self._issue(m)
        m.submodules.to_f = to_f = IntToFp32Pipe(self.merge_w)

        s1_valid, s1_last = Signal(), Signal()
        s1_first, s2_first, s3_first = Signal(), Signal(), Signal()
        m.d.sync += [
            s1_first.eq(self._issued_first),
            s2_first.eq(s1_first),
            s3_first.eq(s2_first),
            s1_valid.eq(issued_valid),
            s1_last.eq(issued_last),
        ]
        s2_valid, s2_last = Signal(), Signal()
        m.d.sync += [s2_valid.eq(s1_valid), s2_last.eq(s1_valid & s1_last)]
        s3_valid, s3_last = Signal(), Signal()
        m.d.sync += [s3_valid.eq(s2_valid), s3_last.eq(s2_valid & s2_last)]
        range_err = Signal()
        out_of_range = []
        terms = []
        for j in range(R):
            rail = rail_data[16 * j : 16 * (j + 1)]
            sfx = "" if R == 1 else f"_{j}"
            # T+1: the rail is decoded as it leaves its memory, and its sign goes onto the
            # significand (a signed sig_w + 1 bit number), so T+2 is the multiply alone --
            # s * (+/- sig) is the same integer as +/- (s * sig).
            e = rail[7:15]
            sig = Signal(sig_w, name=f"sig{sfx}")
            e_eff = Signal(8, name=f"e_eff{sfx}")
            if not self.fp16_rails:
                m.d.comb += sig.eq(Cat(rail[0:7], e != 0))  # hidden bit unless subnormal
                m.d.comb += e_eff.eq(Mux(e == 0, 1, e))
            else:
                e_h = rail[10:15]
                m.d.comb += [
                    sig.eq(
                        Mux(
                            self.rail_fp16,
                            Cat(rail[0:10], e_h != 0),
                            Cat(rail[0:7], e != 0),
                        )
                    ),
                    e_eff.eq(Mux(self.rail_fp16, Mux(e_h == 0, 1, e_h), Mux(e == 0, 1, e))),
                ]
            k = Signal(signed(10), name=f"k{sfx}")
            m.d.comb += k.eq(e_eff - self.rail_exp_base)
            s1_sum = Signal(signed(sum_w), name=f"s1_sum{sfx}")
            s1_ssig = Signal(signed(sig_w + 1), name=f"s1_ssig{sfx}")
            s1_k, s1_nonzero = Signal(signed(10), name=f"s1_k{sfx}"), Signal(name=f"s1_nz{sfx}")
            m.d.sync += [
                s1_sum.eq(self._g_sum(j)),
                s1_ssig.eq(Mux(rail[15], -sig, sig)),
                s1_k.eq(k),
                s1_nonzero.eq(rail[0:15] != 0),
            ]
            s2_p = Signal(signed(prod_w), name=f"s2_p{sfx}")
            s2_k = Signal(self.shift_w, name=f"s2_k{sfx}")
            m.d.sync += [s2_p.eq(s1_sum * s1_ssig), s2_k.eq(s1_k[: self.shift_w])]
            # A zero rail (+0 / -0) adds nothing whatever its shift, so it is never out of
            # range: a palette padded with zeros next to rails 2^-7..2^-3 would otherwise
            # always flag.
            out_of_range.append(s1_nonzero & ((s1_k < 0) | (s1_k > self.shift_max)))
            s3_t = Signal(signed(term_w), name=f"s3_t{sfx}")
            m.d.sync += s3_t.eq(s2_p << s2_k)
            terms.append(s3_t)
        with m.If(self._starting):
            m.d.sync += range_err.eq(0)
        with m.Elif(s1_valid & Cat(*out_of_range).any()):
            m.d.sync += range_err.eq(1)

        if R == 1:
            t_valid, t_last, t_first, t_sum = s3_valid, s3_last, s3_first, terms[0]
        else:  # T+4: the group's R terms summed
            t_valid, t_last, t_first = Signal(), Signal(), Signal()
            t_sum = Signal(signed(wide_w))
            total = terms[0]
            for t in terms[1:]:
                total = total + t
            m.d.sync += [
                t_valid.eq(s3_valid),
                t_last.eq(s3_valid & s3_last),
                t_first.eq(s3_first),
                t_sum.eq(total),
            ]

        acc = Signal(signed(wide_w))
        acc_done = Signal()  # the last term has been added: convert
        done_sig, pending = Signal(), Signal()
        y = Signal(32)
        m.d.comb += [
            self.busy.eq(self._issuing | pending | done_sig),
            self.done.eq(done_sig),
            self.range_error.eq(range_err),
        ]
        if self.batch == 1:
            m.d.comb += self.y_out.eq(y)
        m.d.sync += [done_sig.eq(0), acc_done.eq(0)]
        with m.If(self._starting):
            m.d.sync += pending.eq(1)
        with m.If(t_valid):
            m.d.sync += [acc.eq(Mux(t_first, t_sum, acc + t_sum)), acc_done.eq(t_last)]
        if self.merge_parts > 1:  # the row's other parts' sums added, then the one rounding
            whole, whole_valid = Signal(signed(self.merge_w)), Signal()
            m.d.comb += self.acc_now.eq(acc)
            m.d.sync += [whole.eq(acc + self.merge_in), whole_valid.eq(acc_done)]
            m.d.comb += [to_f.i.eq(whole), to_f.valid_in.eq(whole_valid)]
        else:
            m.d.comb += [to_f.i.eq(acc), to_f.valid_in.eq(acc_done)]
        if self.partial:  # each token's exact sum, in token order, as it goes to be rounded
            wide_all = Signal(self.wide_w * self.batch)
            in_b = Signal(range(max(2, self.batch)))
            m.d.comb += self.wide_out.eq(wide_all)
            with m.If(self._starting):
                m.d.sync += in_b.eq(0)
            with m.Elif(acc_done):
                m.d.sync += [wide_all.word_select(in_b, self.wide_w).eq(acc),
                             in_b.eq(Mux(in_b == self.batch - 1, 0, in_b + 1))]  # fmt: skip
        if self.batch == 1:
            with m.If(to_f.valid_out):
                m.d.sync += [y.eq(to_f.f), done_sig.eq(1), pending.eq(0)]
        else:
            # one conversion per token, in token order: y collects them, done after the last
            y_all = Signal(32 * self.batch)
            out_b = Signal(range(self.batch))
            m.d.comb += self.y_out.eq(y_all)
            with m.If(self._starting):
                m.d.sync += out_b.eq(0)
            with m.Elif(to_f.valid_out):
                m.d.sync += [y_all.word_select(out_b, 32).eq(to_f.f), out_b.eq(out_b + 1)]
                with m.If(out_b == self.batch - 1):
                    m.d.sync += [done_sig.eq(1), pending.eq(0), out_b.eq(0)]
        return m


class RailNetBf16wTile(wiring.Component):
    """BF16-weight tile with the INT8 tile's ports, widened: ``x`` is an
    ``act_w``-bit block-fixed activation, rails are BF16 bits, ``y`` is float32 bits
    (before the host applies the power-of-two scales; see the module docstring)."""

    def __init__(
        self,
        rails: int = RAILS_DEFAULT,
        codebook_depth: int = CODEBOOK_DEPTH,
        act_w: int = ACT_W,
        acc_w: int = ACC_W,
        lanes: int = 3,
        stage_b: str = "exact",
        shift_max: int = SHIFT_MAX,
        codebook_banks: int = 2,
        fp16_rails: bool = False,
        overlap: bool = False,
        external_decoder: bool = False,
        external_rails: bool = False,
        term_reg: bool = False,
        batch: int = 1,
        rmw_reg: bool = False,
        sram: str | None = None,
        acc_lanes: int | None = None,
        defer_depth: int = 32,
        prog_entries: int = 1,
        stage_b_rate: int = 1,
        partial: bool = False,
        k_split: int = 1,
        cb_side: int = 0,
        acc_split: int = 0,
    ):
        if stage_b not in ("exact", "float"):
            raise ValueError(f"stage_b must be 'exact' or 'float', not {stage_b!r}")
        if fp16_rails and stage_b != "exact":
            raise ValueError("FP16 rails need the exact Stage B")
        if lanes not in (3, 4):
            raise ValueError("lanes must be 3 or 4")
        # acc_lanes = 2 (with lanes = 3): two accumulator lanes take routes of up to three
        # terms. A route's third term waits in a FIFO of defer_depth entries (its rail, sign
        # and the beat's activations) and is added by a lane the stream leaves free: the
        # second lane of a one-term weight, both lanes of a weight with no terms (a
        # "bubble": an empty codebook entry; its x is not used). Integer addition in any
        # order is the same sum, so the result is the three-lane tile's, bit for bit, as
        # long as the FIFO never overflows and is empty when the pass ends -- which the
        # driver ensures by placing bubbles in the stream (railnet/runtime/defer_plan.py);
        # ``defer_overflow`` flags a pass where it did not. 98.9 % of Gemma3 1B's weights
        # have at most two terms: one lane fewer, a third less accumulator memory.
        acc_lanes = lanes if acc_lanes is None else acc_lanes
        if acc_lanes != lanes and not (lanes == 3 and acc_lanes == 2):
            raise ValueError("acc_lanes is lanes, or 2 with lanes = 3")
        if acc_lanes < lanes and stage_b != "exact":
            raise ValueError("deferred route terms need the exact Stage B")
        if acc_lanes < lanes and (defer_depth < 2 or defer_depth & (defer_depth - 1)):
            raise ValueError("defer_depth must be a power of two, at least 2")
        self.acc_lanes, self.defer_depth = acc_lanes, defer_depth
        # stage_b_rate = R > 1: Stage B walks R rails a cycle (StageBExact rate, the lanes'
        # accumulators R memories each): a pass's reduction takes rails / R cycles
        if stage_b_rate > 1 and stage_b != "exact":
            raise ValueError("Stage B's R rails a cycle are the exact Stage B's")
        r = stage_b_rate
        if r < 1 or r & (r - 1) or rails % r or (r > 1 and rails < 2 * r):
            raise ValueError("stage_b_rate must be a power of two dividing the rails, at most half")
        self.stage_b_rate = stage_b_rate
        # partial: y_wide holds each token's exact Stage B sum before its rounding -- the
        # tile sums one part of a K-split row (KSplitMerge rounds the parts' sum once)
        if partial and stage_b != "exact":
            raise ValueError("a K-split part needs the exact Stage B")
        self.partial = partial
        self.wide_w = stage_b_wide_w(acc_w, rails, shift_max, fp16_rails)
        # k_split = S > 1: a tile of a K-split grid (RailNetGrid k_split): acc_now out to the
        # row's other tiles, merge_in (their sum) added before the rounding (StageBExact)
        if k_split > 1 and stage_b != "exact":
            raise ValueError("K-split needs the exact Stage B")
        self.k_split = k_split
        self.merge_w = self.wide_w + (k_split - 1).bit_length()
        # prog_entries > 1: the tile's own codebook takes that many entries a programming
        # write (RouteDecoderN; prog_cb_addr is then a word, prog_cb_mask picks the slots)
        self.prog_entries = prog_entries
        # cb_side = S > 0: the two-term codebook layout (RouteDecoderN side): two terms a
        # codebook word, the third terms of a layer's last S entries in a side table
        if not external_decoder:
            side_entries_ok(cb_side, codebook_depth, lanes, prog_entries)
        self.cb_side = cb_side
        # acc_split = L > 0: the lanes keep each rail's sum as its low L bits, written every
        # term, and its high bits, written only on a carry (StageALaneBatched split_low)
        if acc_split and stage_b != "exact":
            raise ValueError("split accumulators are for the exact tile")
        self.acc_split = acc_split
        self.rails, self.codebook_depth = rails, codebook_depth
        self.act_w, self.acc_w, self.lanes = act_w, acc_w, lanes
        self.stage_b, self.shift_max = stage_b, shift_max
        self.codebook_banks = codebook_banks
        self.fp16_rails = fp16_rails
        # overlap: two accumulator banks per lane (StageAInt8Bram banks=2), so Stage B of
        # one pass reads and clears acc_b_bank while the next pass's Stage A accumulates
        # into acc_a_bank. The control (RailNetTop overlap=True) owns both bank bits.
        self.overlap = overlap
        # external_decoder: the tile has no codebook of its own; the grid decodes its route
        # ids (RouteDecoderPair, one codebook for two tiles) and drives t{k}_rail / _sign /
        # _valid, one cycle after the route id, as the tile's own decoder would.
        self.external_decoder = external_decoder
        # external_rails (exact Stage B): no rail memory in the tile; the grid reads one
        # memory for every tile at rail_addr and drives rail_rd_data a cycle later.
        if external_rails and stage_b != "exact":
            raise ValueError("shared rails need the exact Stage B")
        self.external_rails = external_rails
        # term_reg: the decoded route terms are registered before the lanes (x waits a cycle
        # more): the codebook RAM's clock-to-output and the term decode no longer share a
        # cycle with the lanes' accumulator address. Stage A is one cycle deeper.
        self.term_reg = term_reg
        # batch = B > 1: B activation vectors per beat against one set of routes (x holds
        # token b at bits [b * act_w, ...)); B accumulators per rail; y holds B results
        if batch > 1 and stage_b != "exact":
            raise ValueError("batched passes need the exact Stage B")
        self.batch = batch
        # rmw_reg: each lane registers its read-modify-write's new value and writes it a
        # cycle later (StageALaneBatched write_reg): the adder and the accumulator memory's
        # write port are not one path. Stage A is one cycle deeper.
        self.rmw_reg = rmw_reg
        # sram: the lanes' accumulators in OpenRAM sky130 macros ("sky130") or that macro's
        # simulation model ("model"); StageALaneBatched. None: inferred memories.
        if sram is not None and stage_b != "exact":
            raise ValueError("the accumulator macros are for the exact tile")
        self.sram = sram
        ridx_w = max(1, (rails - 1).bit_length())
        gidx_w = max(1, (rails // stage_b_rate - 1).bit_length())
        if external_decoder:
            decoder_ports = {}
            for k in range(lanes):
                decoder_ports |= {
                    f"t{k}_rail": In(ridx_w),
                    f"t{k}_sign": In(1),
                    f"t{k}_valid": In(1),
                }
        else:
            decoder_ports = {
                "route_id": In(16),
                "valid_in": In(1),
                "prog_cb_en": In(1),
                "prog_cb_addr": In(16),
                "prog_cb_data": In(term_width(rails) * lanes * prog_entries),
                "prog_cb_mask": In(prog_entries, init=(1 << prog_entries) - 1),
            }
        super().__init__(
            ({"rail_fp16": In(1)} if fp16_rails else {})
            | ({"acc_a_bank": In(1), "acc_b_bank": In(1)} if overlap else {})
            | (
                {"rail_addr": Out(gidx_w), "rail_rd_data": In(unsigned(16 * stage_b_rate))}
                if external_rails
                else {}
            )
            | decoder_ports
            | {
                "x": In(signed(act_w) if batch == 1 else unsigned(batch * act_w)),
                "flush": In(1),
                "flushing": Out(1),
                "start_reduction": In(1),
                "busy": Out(1),
                "done": Out(1),
                "y": Out(unsigned(32 * batch)),
                "prog_rail_en": In(1),
                "prog_rail_addr": In(max(1, (rails - 1).bit_length())),
                "prog_rail_data": In(unsigned(16)),
                "rail_exp_base": In(8),  # exact Stage B only
                "range_error": Out(1),  # exact Stage B only
                **({"y_wide": Out(unsigned(self.wide_w * batch))} if partial else {}),
                **(
                    {"acc_now": Out(signed(self.wide_w)), "merge_in": In(signed(self.merge_w))}
                    if k_split > 1
                    else {}
                ),
                **({"defer_overflow": Out(1)} if acc_lanes < lanes else {}),
                "active_bank": In(1, init=0),
                "prog_bank": In(1, init=0),
                # 1: Stage B clears each accumulator as it reads it, so the next pass
                # needs no flush (0 when the next pass accumulates onto this one)
                "acc_clear": In(1, init=0),
            }
        )

    def elaborate(self, platform):
        m = Module()
        if self.external_decoder:
            dec = self  # the grid's decoder drives t{k}_rail / _sign / _valid
        else:
            dec = RouteDecoderN(
                rails=self.rails,
                depth=self.codebook_depth,
                lanes=self.lanes,
                banks=self.codebook_banks,
                prog_entries=self.prog_entries,
                side=self.cb_side,
            )
            m.submodules.dec = dec
            m.d.comb += [
                dec.route_id.eq(self.route_id),
                dec.valid_in.eq(self.valid_in),
                dec.prog_en.eq(self.prog_cb_en),
                dec.prog_addr.eq(self.prog_cb_addr),
                dec.prog_data.eq(self.prog_cb_data),
                dec.prog_mask.eq(self.prog_cb_mask),
                dec.active_bank.eq(self.active_bank),
                dec.prog_bank.eq(self.prog_bank),
            ]

        lanes = [
            StageAInt8Bram(
                rails=self.rails,
                act_w=self.act_w,
                acc_w=self.acc_w,
                shared_read_port=True,
                banks=2 if self.overlap else 1,
            )
            if self.batch == 1
            and not self.rmw_reg
            and self.sram is None
            and self.stage_b_rate == 1
            and not self.acc_split
            else StageALaneBatched(
                rails=self.rails,
                act_w=self.act_w,
                acc_w=self.acc_w,
                batch=self.batch,
                banks=2 if self.overlap else 1,
                write_reg=self.rmw_reg,
                sram=self.sram,
                rate=self.stage_b_rate,
                split_low=self.acc_split,
            )
            for _ in range(self.acc_lanes)
        ]
        flushing = Const(0, 1)
        for k, lane in enumerate(lanes):
            setattr(m.submodules, f"lane{k}", lane)
            flushing = flushing | lane.flushing
        # x waits one cycle for the route decoder's registered codebook read (and one more
        # with term_reg, for the registered terms). Every tile keeps its own copy, next to
        # its lanes: merged with the other tiles' (the same bits), one register would feed
        # every lane of the grid (hardware/rtl/synth_attrs.py).
        x_d = Signal.like(self.x, attrs=LOCAL_COPY)
        m.d.sync += x_d.eq(self.x)
        if self.acc_lanes < self.lanes:
            feeds = self._deferred_feeds(m, dec, x_d, flushing)
        else:
            feeds = [
                (
                    x_d,
                    getattr(dec, f"t{k}_rail"),
                    getattr(dec, f"t{k}_sign"),
                    getattr(dec, f"t{k}_valid"),
                )
                for k in range(self.lanes)
            ]
        if self.term_reg:
            if self.acc_lanes < self.lanes:  # each lane's x may differ: one register each
                xs = []
                for k, (x, _r, _s, _v) in enumerate(feeds):
                    x_q = Signal.like(self.x, name=f"x_lane{k}", attrs=LOCAL_COPY)
                    m.d.sync += x_q.eq(x)
                    xs.append(x_q)
            else:
                x_dd = Signal.like(self.x, attrs=LOCAL_COPY)
                m.d.sync += x_dd.eq(x_d)
                xs = [x_dd] * len(feeds)
            registered = []
            for x_q, (_x, rail, sign, valid) in zip(xs, feeds):
                rail_q, sign_q, valid_q = Signal.like(rail), Signal(), Signal()
                m.d.sync += [rail_q.eq(rail), sign_q.eq(sign), valid_q.eq(valid)]
                registered.append((x_q, rail_q, sign_q, valid_q))
            feeds = registered
        for lane, (x, rail, sign, valid) in zip(lanes, feeds):
            m.d.comb += [
                lane.x.eq(x),
                lane.rail.eq(rail),
                lane.sign.eq(sign),
                lane.valid.eq(valid),
                lane.flush.eq(self.flush),
            ]
            if self.overlap:
                m.d.comb += [lane.a_bank.eq(self.acc_a_bank), lane.b_bank.eq(self.acc_b_bank)]
        m.d.comb += self.flushing.eq(flushing)

        if self.stage_b == "exact":
            stg_b = StageBExact(
                rails=self.rails,
                acc_w=self.acc_w,
                lanes=self.acc_lanes,
                shift_max=self.shift_max,
                fp16_rails=self.fp16_rails,
                external_rails=self.external_rails,
                batch=self.batch,
                rate=self.stage_b_rate,
                partial=self.partial,
                merge_parts=self.k_split,
            )
            m.d.comb += [
                stg_b.rail_exp_base.eq(self.rail_exp_base),
                self.range_error.eq(stg_b.range_error),
            ]
            if self.partial:
                m.d.comb += self.y_wide.eq(stg_b.wide_out)
            if self.k_split > 1:
                m.d.comb += [self.acc_now.eq(stg_b.acc_now), stg_b.merge_in.eq(self.merge_in)]
            if self.external_rails:
                m.d.comb += [
                    self.rail_addr.eq(stg_b.g_addr),
                    stg_b.rail_rd_data.eq(self.rail_rd_data),
                ]
            if self.fp16_rails:
                m.d.comb += stg_b.rail_fp16.eq(self.rail_fp16)
        else:
            stg_b = StageBBf16w(rails=self.rails, acc_w=self.acc_w, lanes=self.lanes)
        m.submodules.stg_b = stg_b
        m.d.comb += [
            stg_b.start.eq(self.start_reduction),
            stg_b.rail_prog_en.eq(self.prog_rail_en),
            stg_b.rail_prog_addr.eq(self.prog_rail_addr),
            stg_b.rail_prog_data.eq(self.prog_rail_data),
            stg_b.active_bank.eq(self.active_bank),
            stg_b.prog_bank.eq(self.prog_bank),
            self.busy.eq(stg_b.busy),
            self.done.eq(stg_b.done),
            self.y.eq(stg_b.y_out),
        ]
        for k, lane in enumerate(lanes):
            m.d.comb += [
                lane.g_addr.eq(stg_b.g_addr),
                getattr(stg_b, f"g{k}_data").eq(lane.g_data),
                lane.clear.eq(self.acc_clear & stg_b.g_clear),
            ]
        return m

    def _deferred_feeds(self, m: Module, dec, x_d, flushing) -> list:
        """The two accumulator lanes' (x, rail, sign, valid) with each route's third term
        deferred (``acc_lanes=2``): a FIFO of ``defer_depth`` (activations, rail, sign)
        entries, filled by third terms and emptied into the lanes a weight leaves free --
        lane 0 when the weight has no terms, lane 1 when it has at most one, oldest entry
        first. A memory with one write and two asynchronous read ports (the head and the
        entry after it): distributed RAM on an FPGA, flip-flops in standard cells. Cleared
        by a flush. A third term arriving at a full FIFO is dropped and flagged:
        ``defer_overflow`` holds from one pass's Stage B start to the next, as
        ``range_error`` does."""
        depth = self.defer_depth
        ridx_w = max(1, (self.rails - 1).bit_length())
        xw = len(x_d)
        fifo = Memory(shape=unsigned(xw + ridx_w + 1), depth=depth, init=[])
        m.submodules.defer_fifo = fifo
        wr = fifo.write_port()
        heads = [fifo.read_port(domain="comb") for _ in range(2)]
        rd, wptr = Signal(range(depth)), Signal(range(depth))
        count = Signal(range(depth + 1))
        t = [
            (getattr(dec, f"t{k}_rail"), getattr(dec, f"t{k}_sign"), getattr(dec, f"t{k}_valid"))
            for k in range(3)
        ]
        accept = ~self.flush & ~flushing  # what a lane takes now, it adds
        pop0, pop1 = Signal(), Signal()
        m.d.comb += [
            pop0.eq(accept & ~t[0][2] & (count != 0)),
            # the head when lane 0 did not take it, the entry after it when it did
            pop1.eq(accept & ~t[1][2] & Mux(pop0, count >= 2, count != 0)),
            heads[0].addr.eq(rd),
            heads[1].addr.eq(rd + pop0),  # wraps: the depth is a power of two
        ]
        feeds = []
        for k, pop in enumerate((pop0, pop1)):
            rail, sign, valid = t[k]
            entry = heads[k].data
            x_k, rail_k, sign_k, valid_k = Signal.like(x_d), Signal(ridx_w), Signal(), Signal()
            m.d.comb += [
                x_k.eq(Mux(valid, x_d, entry[:xw])),
                rail_k.eq(Mux(valid, rail, entry[xw : xw + ridx_w])),
                sign_k.eq(Mux(valid, sign, entry[xw + ridx_w])),
                valid_k.eq(valid | pop),
            ]
            feeds.append((x_k, rail_k, sign_k, valid_k))
        push = t[2][2]
        pops = Signal(range(3))
        m.d.comb += pops.eq(pop0 + pop1)
        overflow = Signal()
        m.d.comb += overflow.eq(push & accept & (count - pops == depth))
        take = Signal()
        m.d.comb += [
            take.eq(push & accept & ~overflow),
            wr.en.eq(take),
            wr.addr.eq(wptr),
            wr.data.eq(Cat(x_d, t[2][0], t[2][1])),
        ]
        with m.If(self.flush):
            m.d.sync += [rd.eq(0), wptr.eq(0), count.eq(0)]
        with m.Else():
            m.d.sync += [rd.eq(rd + pops), count.eq(count - pops + take)]
            with m.If(take):
                m.d.sync += wptr.eq(wptr + 1)
        seen, flag = Signal(), Signal()
        with m.If(self.start_reduction):
            m.d.sync += [flag.eq(seen | overflow), seen.eq(0)]
        with m.Elif(overflow):
            m.d.sync += seen.eq(1)
        m.d.comb += self.defer_overflow.eq(flag)
        return feeds


__all__ = [
    "KSplitMerge",
    "stage_b_wide_w",
    "ACC_W",
    "CARD_ACC_W",
    "ACT_W",
    "SHIFT_MAX",
    "IntToFp32",
    "IntToFp32Pipe",
    "RailNetBf16wTile",
    "RouteDecoderN",
    "RouteDecoderPair",
    "StageALaneBatched",
    "StageBBf16w",
    "StageBExact",
    "side_entries_ok",
    "term_width",
]
