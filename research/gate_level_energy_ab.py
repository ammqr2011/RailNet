"""Gate-level A/B: what one weight costs in a dense multiply-accumulate and in RailNet.

The user's question: RailNet removes most multiplies but roughly doubles the adds, so
what is actually gained? This answers it for the arithmetic, from synthesized gates and
real data rather than per-operation energies from the literature.

Four combinational datapaths, written here in Amaranth at the RTL's own widths, are
synthesized by Yosys to static CMOS gates (``abc -g cmos3``: NAND, NOR, AOI3, OAI3, NOT):

  dense_bf16   BF16 activation x BF16 weight, product added into an FP32 accumulator
               (a typical accelerator's MAC; not exact).
  dense_exact  32-bit block-fixed activation x BF16 weight, shifted by the weight's
               exponent and added into a 101-bit integer accumulator: a dense MAC as
               exact as RailNet (the same activations, one rounding at the end).
  rail_a       RailNet Stage A, one route term: acc +/- x, 48-bit accumulator, 32-bit
               activation (hardware/rtl/bf16w_tile.py StageALaneBatched).
  rail_b       RailNet Stage B, one rail: s = G0 + G1 + G2, s x (+/- significand),
               shifted, added into the 115-bit accumulator (StageBExact).

Each netlist is then simulated, gate by gate, on the operand stream a real row produces:
Gemma 3 1B layer 0's q_proj (K = 1,152) and down_proj (K = 6,912), their real BF16
weights, their real 256-rail routes from the compiler and real activations (the layer's
inputs for a real prompt, from transformers). Every gate output's toggles are counted and
weighted by the capacitance it switches (2 units per gate input it drives, plus its own
driver's drains): a zero-delay switched-capacitance proxy. Per weight:

  dense:   1 op
  RailNet: t Stage A ops (t = the tensor's measured route terms a weight) + R / K Stage B ops

Evidence tier: gate counts MEASURED (synthesis); switching SIMULATED on real data; energy
per weight MODELLED (switched capacitance, not a PDK's power analysis). Not counted, and
reported separately as bits moved per weight: weight / route fetch and the accumulators'
storage (RailNet's Stage A reads and writes a 48-bit rail accumulator in SRAM for every
term). Zero-delay simulation misses glitches, which are largest in multipliers: it
undercounts the dense designs more than RailNet's adder.

    python3.13 research/gate_level_energy_ab.py --out results/gate_level_energy_ab.json
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amaranth import Cat, Const, Module, Mux, Signal, signed  # noqa: E402
from amaranth.back import rtlil  # noqa: E402
from amaranth.lib import wiring  # noqa: E402
from amaranth.lib.wiring import In, Out  # noqa: E402

from hardware.rtl.fp32 import CombFp32Adder  # noqa: E402

ACT_W, SHIFT_MAX, RAILS, LANES = 32, 47, 256, 3
# Stage A accumulator width: 48 in the RTL; RAILNET_ACC_W sets another (results/accumulator_width.json
# measures what each compiled tensor needs) -- the adder, the register file words and Stage B follow it
ACC_W = int(os.environ.get("RAILNET_ACC_W", "48"))
SHIFT_W = SHIFT_MAX.bit_length()
DENSE_W = ACT_W + 9 + SHIFT_MAX + 13  # x * (+/- sig) shifted, summed over up to 2^13 inputs
SUM_W = ACC_W + 2
B_PROD_W = SUM_W + 9
B_TERM_W = B_PROD_W + SHIFT_MAX
B_WIDE_W = B_TERM_W + RAILS.bit_length()


def _bf16_sig_shift(m: Module, w, base, name: str):
    """A BF16 value's signed significand (+/- 1.mmmmmmm, subnormal without the hidden bit)
    and its shift above ``base`` (StageBExact's decode)."""
    e = w[7:15]
    sig = Signal(8, name=f"{name}_sig")
    e_eff = Signal(8, name=f"{name}_e")
    ssig = Signal(signed(9), name=f"{name}_ssig")
    k = Signal(signed(10), name=f"{name}_k")
    m.d.comb += [
        sig.eq(Cat(w[0:7], e != 0)),
        e_eff.eq(Mux(e == 0, 1, e)),
        ssig.eq(Mux(w[15], -sig, sig)),
        k.eq(e_eff - base),
    ]
    return ssig, k[:SHIFT_W]


class DenseBf16Mac(wiring.Component):
    x: In(16)
    w: In(16)
    acc: In(32)
    out: Out(32)

    def elaborate(self, platform):
        m = Module()
        ex, ew = self.x[7:15], self.w[7:15]
        zero = (ex == 0) | (ew == 0)  # subnormals flushed to zero
        prod = Signal(16)
        m.d.comb += prod.eq(Cat(self.x[0:7], 1) * Cat(self.w[0:7], 1))
        top = prod[15]
        e = Signal(10)
        m.d.comb += e.eq(ex + ew - 127 + top)
        mant = Mux(top, Cat(Const(0, 8), prod[0:15]), Cat(Const(0, 9), prod[0:14]))
        p32 = Signal(32)
        m.d.comb += p32.eq(Mux(zero, 0, Cat(mant, e[0:8], self.x[15] ^ self.w[15])))
        m.submodules.add = add = CombFp32Adder()
        m.d.comb += [add.a.eq(self.acc), add.b.eq(p32), add.sub.eq(0), self.out.eq(add.res)]
        return m


class DenseExactMac(wiring.Component):
    x: In(signed(ACT_W))
    w: In(16)
    base: In(8)
    acc: In(signed(DENSE_W))
    out: Out(signed(DENSE_W))

    def elaborate(self, platform):
        m = Module()
        ssig, k = _bf16_sig_shift(m, self.w, self.base, "w")
        p = Signal(signed(ACT_W + 9))
        t = Signal(signed(ACT_W + 9 + SHIFT_MAX))
        m.d.comb += [p.eq(self.x * ssig), t.eq(p << k), self.out.eq(self.acc + t)]
        return m


class RailStageA(wiring.Component):
    x: In(signed(ACT_W))
    neg: In(1)
    acc: In(signed(ACC_W))
    out: Out(signed(ACC_W))

    def elaborate(self, platform):
        m = Module()
        m.d.comb += self.out.eq(self.acc + Mux(self.neg, -self.x, self.x))  # StageALaneBatched
        return m


class RailStageB(wiring.Component):
    g0: In(signed(ACC_W))
    g1: In(signed(ACC_W))
    g2: In(signed(ACC_W))
    rail: In(16)
    base: In(8)
    acc: In(signed(B_WIDE_W))
    out: Out(signed(B_WIDE_W))

    def elaborate(self, platform):
        m = Module()
        ssig, k = _bf16_sig_shift(m, self.rail, self.base, "r")
        s = Signal(signed(SUM_W))
        p = Signal(signed(B_PROD_W))
        t = Signal(signed(B_TERM_W))
        m.d.comb += [
            s.eq(self.g0 + self.g1 + self.g2),
            p.eq(s * ssig),
            t.eq(p << k),
            self.out.eq(self.acc + t),
        ]
        return m


DESIGNS = {
    "dense_bf16": DenseBf16Mac,
    "dense_exact": DenseExactMac,
    "rail_a": RailStageA,
    "rail_b": RailStageB,
}

# static CMOS: transistors on each gate's output node (its drains) and per input (gate load)
SELF_CAP = {"$_NOT_": 2, "$_NAND_": 3, "$_NOR_": 3, "$_AOI3_": 4, "$_OAI3_": 4, "$_BUF_": 2}
IN_CAP = 2
YOSYS = shutil.which("yosys") or shutil.which("yowasp-yosys")


def synthesize(name: str, workdir: Path, comp=None) -> dict:
    """``name``'s design (or ``comp``, any combinational component) to CMOS gates."""
    comp = DESIGNS[name]() if comp is None else comp
    il = workdir / f"{name}.il"
    il.write_text(rtlil.convert(comp, name="top"))
    js = workdir / f"{name}.json"
    # names relative to workdir, run there: YoWASP's Yosys sees only its working directory
    script = (
        f"read_rtlil {il.name}; synth -flatten -top top; abc -g cmos3; opt_clean -purge; "
        f"tee -o {name}.stat stat -tech cmos; write_json {js.name}"
    )
    subprocess.run([YOSYS or "yosys", "-q", "-p", script], check=True, cwd=workdir)
    stat = (workdir / f"{name}.stat").read_text()
    transistors = None
    for line in stat.splitlines():
        if "Estimated number of transistors" in line:
            transistors = int(line.split(":")[1].strip().rstrip("+"))
    net = json.loads(js.read_text())["modules"]["top"]
    return {"netlist": net, "transistors": transistors, "stat": stat}


class GateSim:
    """Zero-delay simulation of a flattened gate netlist on many operand vectors at once."""

    def __init__(self, net: dict):
        self.ports = {k: v for k, v in net["ports"].items()}
        cells = list(net["cells"].values())
        self.types = {}
        driver = {}
        for c in cells:
            if c["type"] not in SELF_CAP:
                raise ValueError(f"unexpected cell {c['type']}")
            driver[c["connections"]["Y"][0]] = c
        # topological order (the netlist is combinational)
        order, state = [], {}

        def visit(c):
            stack = [(c, False)]
            while stack:
                cell, done = stack.pop()
                y = cell["connections"]["Y"][0]
                if done:
                    state[y] = 2
                    order.append(cell)
                    continue
                if state.get(y):
                    continue
                state[y] = 1
                stack.append((cell, True))
                for pin in ("A", "B", "C"):
                    if pin in cell["connections"]:
                        b = cell["connections"][pin][0]
                        if isinstance(b, int) and b in driver and not state.get(b):
                            stack.append((driver[b], False))

        for c in cells:
            visit(c)
        self.order = order
        # load per net: 2 per driven gate input, plus the driver's drains
        load: dict = {}
        for c in cells:
            for pin in ("A", "B", "C"):
                if pin in c["connections"]:
                    b = c["connections"][pin][0]
                    if isinstance(b, int):
                        load[b] = load.get(b, 0) + IN_CAP
        for c in cells:
            y = c["connections"]["Y"][0]
            load[y] = load.get(y, 0) + SELF_CAP[c["type"]]
        self.load = load
        self.gates = len(cells)

    def run(self, inputs: dict[str, np.ndarray], prev: dict | None):
        """inputs: port -> (n, width) bool. Returns (outputs, switched load, last vector)."""
        val: dict = {}
        n = next(iter(inputs.values())).shape[0]
        for name, p in self.ports.items():
            if p["direction"] == "input":
                bits = inputs[name]
                for i, b in enumerate(p["bits"]):
                    if isinstance(b, int):
                        val[b] = bits[:, i]
        const = {"0": np.zeros(n, bool), "1": np.ones(n, bool), "x": np.zeros(n, bool)}

        def get(b):
            return val[b] if isinstance(b, int) else const[b]

        for c in self.order:
            cc, t = c["connections"], c["type"]
            a = get(cc["A"][0])
            if t == "$_NOT_":
                y = ~a
            elif t == "$_BUF_":
                y = a
            else:
                b = get(cc["B"][0])
                if t == "$_NAND_":
                    y = ~(a & b)
                elif t == "$_NOR_":
                    y = ~(a | b)
                elif t == "$_AOI3_":
                    y = ~((a & b) | get(cc["C"][0]))
                else:  # $_OAI3_
                    y = ~((a | b) & get(cc["C"][0]))
            val[cc["Y"][0]] = y
        switched = 0.0
        last = {}
        for b, ld in self.load.items():
            v = val.get(b)
            if v is None:
                continue
            tg = int(np.count_nonzero(v[1:] != v[:-1]))
            if prev is not None and b in prev:
                tg += int(v[0] != prev[b])
            switched += tg * ld
            last[b] = v[-1]
        outs = {}
        for name, p in self.ports.items():
            if p["direction"] == "output":
                outs[name] = np.stack([get(b) for b in p["bits"]], axis=1)
        return outs, switched, last


def to_bits(vals, width: int) -> np.ndarray:
    """Python ints (two's complement, any sign) -> (n, width) bool, LSB first."""
    mask = (1 << width) - 1
    out = np.zeros((len(vals), width), bool)
    for i, v in enumerate(vals):
        u = int(v) & mask
        for k in range(width):
            if (u >> k) & 1:
                out[i, k] = True
    return out


def wrap(v: int, width: int) -> int:
    """v as a signed ``width``-bit number (what a narrower signal keeps)."""
    v &= (1 << width) - 1
    return v - (1 << width) if v >> (width - 1) else v


def from_bits(bits: np.ndarray, signed_: bool) -> list[int]:
    w = bits.shape[1]
    out = []
    for row in bits:
        v = 0
        for k in np.flatnonzero(row):
            v |= 1 << int(k)
        if signed_ and v >> (w - 1):
            v -= 1 << w
        out.append(v)
    return out


def simulate(sim: GateSim, stream: dict[str, np.ndarray], check=None, chunk: int = 4096):
    n = next(iter(stream.values())).shape[0]
    prev, total, bad = None, 0.0, 0
    for s in range(0, n, chunk):
        part = {k: v[s : s + chunk] for k, v in stream.items()}
        outs, sw, prev = sim.run(part, prev)
        total += sw
        if check is not None:
            bad += check(s, outs)
    return total, n, bad


# ---------------------------------------------------------------------------------------
# real data


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, round to nearest even."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    return r.astype(np.uint16)


def bf16_value(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, np.uint32) << 16).view(np.float32)


def capture_activations(model_dir: str, prompt: str, tokens: int) -> dict[str, np.ndarray]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32, num_hidden_layers=1
    )
    model.eval()
    got: dict[str, np.ndarray] = {}
    layer = model.model.layers[0]

    def hook(key):
        def f(mod, args):
            got[key] = args[0][0].detach().float().numpy().copy()

        return f

    layer.self_attn.q_proj.register_forward_pre_hook(hook("q_proj"))
    layer.mlp.down_proj.register_forward_pre_hook(hook("down_proj"))
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        model(ids)
    del model
    # the last `tokens` positions (past the BOS token's outlier activations)
    return {k: v[-tokens:] for k, v in got.items()}


def block_fixed(x: np.ndarray) -> np.ndarray:
    """One vector to 32-bit block-fixed-point integers (one power-of-two scale)."""
    mx = float(np.max(np.abs(x)))
    e = int(np.ceil(np.log2(mx))) if mx > 0 else 0
    return np.round(x.astype(np.float64) * 2.0 ** (ACT_W - 2 - e)).astype(np.int64)


def logic_area(syn: dict, results: list) -> dict:
    """Transistors of logic to take one weight a cycle (MEASURED gate counts; the sharing DERIVED).

    Dense: one MAC. RailNet: LANES Stage A adders (a weight's terms side by side) plus the
    Stage B unit, which a row needs for R cycles out of K, so one serves K / R lane groups.
    The rail accumulators (LANES x R x 48 bits of SRAM a lane group) are storage, listed
    apart: in 6-transistor bitcells they are what a lane group's area is mostly made of."""
    t = {k: v["transistors"] or v.get("area_um2") for k, v in syn.items()}
    out = {"dense_bf16": t["dense_bf16"], "dense_exact": t["dense_exact"], "railnet": {}}
    for r in results:
        k = r["shape"][1]
        logic = LANES * t["rail_a"] + t["rail_b"] * RAILS / k
        out["railnet"][r["tensor"]] = {
            "K": k,
            "logic": round(logic),
            "vs_dense_exact": round(logic / t["dense_exact"], 3),
            "vs_dense_bf16": round(logic / t["dense_bf16"], 3),
        }
    bits = LANES * RAILS * ACC_W
    out["railnet_accumulator_sram_bits_per_lane_group"] = bits
    out["railnet_accumulator_sram_6t_transistors"] = 6 * bits
    return out


def rail_count_energy(results: list, sweep_path: str = "results/rail_count_sweep.json") -> dict:
    """Energy a weight at other rail counts: t(R) Stage A ops (MEASURED t, rail_count_sweep)
    and R / K Stage B ops, at this run's per-op energies (MODELLED; per-op energy taken as
    independent of R -- the Stage B accumulator grows by one bit per doubling)."""
    if not os.path.exists(sweep_path):
        return {}
    sweep = json.load(open(sweep_path))["rows"]
    out = {}
    for r in results:
        k = r["shape"][1]
        op = r.get("switched_cap_per_op") or r["pj_per_op"]
        ea, eb = op["rail_a"], op["rail_b"]
        dense = op["dense_exact"]
        rows = []
        for s in sweep:
            if s["tensor"] != r["tensor"] or not s.get("exact"):
                continue
            e = s["mean_terms"] * ea + s["rails"] / k * eb
            rows.append(
                {
                    "rails": s["rails"],
                    "mean_terms": s["mean_terms"],
                    "energy_per_weight": round(e, 1),
                    "vs_dense_exact": round(e / dense, 3),
                }
            )
        if rows:
            best = min(rows, key=lambda x: x["energy_per_weight"])
            out[r["tensor"]] = {"K": k, "by_rails": rows, "best_rails": best["rails"]}
    return out


def model_projection(
    results: list,
    shapes_path: str = "results/mul_reduction_by_model.json",
    campaign_path: str = "results/model_campaign.json",
) -> dict:
    """Arithmetic energy a weight for whole models (MODELLED): t Stage A ops and, per weight,
    256 x rows / weights Stage B ops (= 1 - the model's multiply saving, from its shapes),
    at this run's per-op energies (the two tensors' mean). t: the campaign's measured route
    terms a weight (mean, and its largest for a bound)."""
    if not (os.path.exists(shapes_path) and os.path.exists(campaign_path)):
        return {}
    per = {
        k: float(np.mean([(r.get("switched_cap_per_op") or r["pj_per_op"])[k] for r in results]))
        for k in ("dense_bf16", "dense_exact", "rail_a", "rail_b")
    }
    ts = [
        m["compile"]["mean_terms_a_weight"]
        for m in json.load(open(campaign_path))["models"]
        if m.get("compile", {}).get("mean_terms_a_weight")
    ]
    t_mean, t_max = float(np.mean(ts)), float(np.max(ts))
    rows = []
    for m in json.load(open(shapes_path))["models"]:
        b = 1.0 - m["mul_reduction_from_shapes"]
        e = t_mean * per["rail_a"] + b * per["rail_b"]
        e_hi = t_max * per["rail_a"] + b * per["rail_b"]
        rows.append(
            {
                "model": m["model"],
                "stage_b_ops_per_weight": round(b, 4),
                "vs_dense_exact": round(e / per["dense_exact"], 3),
                "vs_dense_bf16": round(e / per["dense_bf16"], 3),
                "vs_dense_bf16_at_max_terms": round(e_hi / per["dense_bf16"], 3),
            }
        )
    return {
        "per_op": {k: round(v, 1) for k, v in per.items()},
        "terms_mean": round(t_mean, 4),
        "terms_max": round(t_max, 4),
        "models": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model_data_gemma3_1b")
    ap.add_argument("--tensor", action="append", default=[])
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument(
        "--prompt",
        default="The quick brown fox jumps over the lazy dog, and then it runs back home",
    )
    ap.add_argument(
        "--liberty",
        default=None,
        help="a cell library (sky130_fd_sc_hd liberty): map to its cells, simulate with its "
        "functions and take each design's energy from OpenSTA (research/sky130_power.py)",
    )
    ap.add_argument(
        "--period-ns", type=float, default=10.0, help="--liberty: one operation a period"
    )
    ap.add_argument(
        "--wire-load",
        default="Small",
        help="--liberty: the library's wire-load model for the energies (each also without wires)",
    )
    ap.add_argument("--out", default="results/gate_level_energy_ab.json")
    a = ap.parse_args()
    tensors = a.tensor or [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]

    from railnet.compiler.compiler import RailNetCompiler
    from railnet.safetensors_reader import read_tensor_bits

    t0 = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="gate_ab_"))
    syn = {}
    sp = None
    if a.liberty:
        import sky130_power as sp

        for name in DESIGNS:
            syn[name] = sp.synthesize(DESIGNS[name](), name, work, Path(a.liberty))
            syn[name]["transistors"] = None
            print(f"{name}: {syn[name]['cells']} cells, {syn[name]['area_um2']} um2", flush=True)
        sims = {k: sp.LibSim(v["netlist"], Path(a.liberty)) for k, v in syn.items()}
    else:
        for name in DESIGNS:
            syn[name] = synthesize(name, work)
            print(f"{name}: {syn[name]['transistors']} transistors", flush=True)
        sims = {k: GateSim(v["netlist"]) for k, v in syn.items()}
    power = {}

    def per_op(name, e_, n_, tname):
        """Energy an operation: switched capacitance units, or (--liberty) OpenSTA's pJ."""
        if sp is None:
            return e_ / n_
        p = sp.sta_power(
            sims[name], syn[name]["verilog"], Path(a.liberty), a.period_ns, a.wire_load
        )
        p0 = sp.sta_power(sims[name], syn[name]["verilog"], Path(a.liberty), a.period_ns, None)
        power.setdefault(tname, {})[name] = {
            "pj_per_op": p["pj_per_op"],
            "watts": p["watts"],
            "pj_per_op_no_wires": p0["pj_per_op"],
            "vectors": p["vectors"],
        }
        sims[name].reset()
        return p["pj_per_op"]["dynamic"]

    acts = capture_activations(a.model_dir, a.prompt, a.tokens)
    print("activations", {k: v.shape for k, v in acts.items()}, flush=True)
    model_file = os.path.join(a.model_dir, "model.safetensors")

    results = []
    rng = np.random.default_rng(0)
    for tname in tensors:
        key = "q_proj" if "q_proj" in tname else "down_proj"
        raw, shape, fmt = read_tensor_bits(tname, model_file=model_file)
        out_f, in_f = int(shape[0]), int(shape[1])
        wbits = np.asarray(raw, dtype=np.uint16).reshape(out_f, in_f)
        comp = RailNetCompiler(model="generic", default_dtype=fmt)
        ct = comp.compile_tensor(
            raw, dtype=fmt, rails=RAILS, max_terms=3, name=tname, shape=(out_f, in_f)
        )
        rails_bits = np.asarray(ct.rails_bits, dtype=np.uint16)
        rail_vals = bf16_value(rails_bits).astype(np.float64)
        routes = ct.routes
        # the sign convention: whichever reading rebuilds every sampled weight exactly
        items = list(routes.items())[:2000]
        conventions = {
            "pm1": lambda s: -1 if s < 0 else 1,
            "one_neg": lambda s: -1 if s == 1 else 1,
            "zero_neg": lambda s: -1 if s == 0 else 1,
        }
        term_sign = None
        for fn in conventions.values():
            if all(
                sum(fn(s) * rail_vals[r] for r, s in terms)
                == float(bf16_value(np.array([b], np.uint16))[0])
                for b, terms in items
            ):
                term_sign = fn
                break
        if term_sign is None:
            raise RuntimeError("no sign convention rebuilds the routes")
        ids = wbits.reshape(-1)
        uniq, counts = np.unique(ids, return_counts=True)
        mean_terms = float(
            sum(len(routes[int(u)]) * c for u, c in zip(uniq, counts)) / counts.sum()
        )
        nz = rail_vals != 0
        rail_e = ((rails_bits >> 7) & 0xFF).astype(int)
        rail_base = int(np.min(np.where(rail_e == 0, 1, rail_e)[nz]))
        w_e = ((wbits >> 7) & 0xFF).astype(int)
        w_nz = (wbits & 0x7FFF) != 0
        w_base = int(np.min(np.where(w_e == 0, 1, w_e)[w_nz]))
        w_span = int(np.max(np.where(w_e == 0, 1, w_e)[w_nz])) - w_base
        rows = sorted(rng.choice(out_f, size=a.rows, replace=False).tolist())
        X = acts[key]

        lane_streams = [{"x": [], "neg": [], "acc": []} for _ in range(LANES)]
        lane_gold: list[list[int]] = [[] for _ in range(LANES)]
        ds = {"x": [], "w": [], "acc": []}
        de = {"x": [], "w": [], "acc": []}
        bs = {"g0": [], "g1": [], "g2": [], "rail": [], "acc": []}
        dense_bf16_gold, dense_exact_gold, b_gold = [], [], []
        for tok in range(X.shape[0]):
            x = X[tok].astype(np.float32)
            xb = bf16_bits(x)
            xi = block_fixed(x)
            for i in rows:
                w = wbits[i]
                # dense BF16 MAC: acc in float32, product exact in float32
                acc = np.float32(0)
                prod = bf16_value(xb) * bf16_value(w)
                for j in range(in_f):
                    ds["x"].append(int(xb[j]))
                    ds["w"].append(int(w[j]))
                    ds["acc"].append(int(np.array([acc], np.float32).view(np.uint32)[0]))
                    acc = np.float32(acc + prod[j])
                    dense_bf16_gold.append(int(np.array([acc], np.float32).view(np.uint32)[0]))
                # dense exact MAC: integers
                acc_i = 0
                for j in range(in_f):
                    wj = int(w[j])
                    e = (wj >> 7) & 0xFF
                    sig = (wj & 0x7F) | (0x80 if e else 0)
                    sig = -sig if wj >> 15 else sig
                    k = (max(e, 1) - w_base) & ((1 << SHIFT_W) - 1)
                    de["x"].append(int(xi[j]))
                    de["w"].append(wj)
                    de["acc"].append(acc_i)
                    acc_i += wrap((int(xi[j]) * sig) << k, ACT_W + 9 + SHIFT_MAX)
                    dense_exact_gold.append(acc_i)
                # RailNet Stage A: term t of each weight on lane t, a rail accumulator per lane
                G = [[0] * RAILS for _ in range(LANES)]
                for j in range(in_f):
                    for t_i, (r, s) in enumerate(routes[int(w[j])]):
                        neg = term_sign(s) < 0
                        L = lane_streams[t_i]
                        L["x"].append(int(xi[j]))
                        L["neg"].append(int(neg))
                        L["acc"].append(G[t_i][r])
                        G[t_i][r] += -int(xi[j]) if neg else int(xi[j])
                        lane_gold[t_i].append(G[t_i][r])
                # RailNet Stage B: every rail once
                acc_b = 0
                for r in range(RAILS):
                    rb = int(rails_bits[r])
                    e = (rb >> 7) & 0xFF
                    sig = (rb & 0x7F) | (0x80 if e else 0)
                    sig = -sig if rb >> 15 else sig
                    k = (max(e, 1) - rail_base) & ((1 << SHIFT_W) - 1)
                    s_sum = G[0][r] + G[1][r] + G[2][r]
                    bs["g0"].append(G[0][r])
                    bs["g1"].append(G[1][r])
                    bs["g2"].append(G[2][r])
                    bs["rail"].append(rb)
                    bs["acc"].append(acc_b)
                    acc_b += wrap((s_sum * sig) << k, B_TERM_W)
                    b_gold.append(acc_b)

        def bits_of(lst, width):
            return to_bits(lst, width)

        energy, ops, checks = {}, {}, {}
        # dense_bf16
        st = {"x": bits_of(ds["x"], 16), "w": bits_of(ds["w"], 16), "acc": bits_of(ds["acc"], 32)}

        def chk_bf16(s, outs):
            got = from_bits(outs["out"], False)
            ref = dense_bf16_gold[s : s + len(got)]
            return sum(1 for g, r in zip(got, ref) if g != r)

        e_, n_, bad = simulate(sims["dense_bf16"], st, chk_bf16)
        energy["dense_bf16"], ops["dense_bf16"], checks["dense_bf16"] = (
            per_op("dense_bf16", e_, n_, tname),
            n_,
            bad,
        )
        # dense_exact
        st = {
            "x": bits_of(de["x"], ACT_W),
            "w": bits_of(de["w"], 16),
            "base": bits_of([w_base] * len(de["x"]), 8),
            "acc": bits_of(de["acc"], DENSE_W),
        }

        def chk_exact(s, outs):
            got = from_bits(outs["out"], True)
            ref = dense_exact_gold[s : s + len(got)]
            return sum(1 for g, r in zip(got, ref) if g != r)

        e_, n_, bad = simulate(sims["dense_exact"], st, chk_exact)
        energy["dense_exact"], ops["dense_exact"], checks["dense_exact"] = (
            per_op("dense_exact", e_, n_, tname),
            n_,
            bad,
        )
        # rail_a, per lane
        tot_e, tot_n, tot_bad = 0.0, 0, 0
        per_lane = []
        for L, gold in zip(lane_streams, lane_gold):
            if not L["x"]:
                per_lane.append(0)
                continue
            st = {
                "x": bits_of(L["x"], ACT_W),
                "neg": bits_of(L["neg"], 1),
                "acc": bits_of(L["acc"], ACC_W),
            }

            def chk_a(s, outs, gold=gold):
                got = from_bits(outs["out"], True)
                return sum(1 for g, r in zip(got, gold[s : s + len(got)]) if g != r)

            e_, n_, bad = simulate(sims["rail_a"], st, chk_a)
            tot_e, tot_n, tot_bad = tot_e + e_, tot_n + n_, tot_bad + bad
            per_lane.append(n_)
        energy["rail_a"], ops["rail_a"], checks["rail_a"] = (
            per_op("rail_a", tot_e, tot_n, tname),
            tot_n,
            tot_bad,
        )
        # rail_b
        st = {
            "g0": bits_of(bs["g0"], ACC_W),
            "g1": bits_of(bs["g1"], ACC_W),
            "g2": bits_of(bs["g2"], ACC_W),
            "rail": bits_of(bs["rail"], 16),
            "base": bits_of([rail_base] * len(bs["g0"]), 8),
            "acc": bits_of(bs["acc"], B_WIDE_W),
        }

        def chk_b(s, outs):
            got = from_bits(outs["out"], True)
            return sum(1 for g, r in zip(got, b_gold[s : s + len(got)]) if g != r)

        e_, n_, bad = simulate(sims["rail_b"], st, chk_b)
        energy["rail_b"], ops["rail_b"], checks["rail_b"] = per_op("rail_b", e_, n_, tname), n_, bad

        weights = len(rows) * X.shape[0] * in_f
        a_per_w = ops["rail_a"] / weights
        b_per_w = ops["rail_b"] / weights
        rail_per_w = a_per_w * energy["rail_a"] + b_per_w * energy["rail_b"]
        row = {
            "tensor": tname,
            "shape": [out_f, in_f],
            "rows": rows,
            "tokens": int(X.shape[0]),
            "weights_simulated": weights,
            "mean_terms_tensor": round(mean_terms, 4),
            "stage_a_ops_per_weight": round(a_per_w, 4),
            "stage_b_ops_per_weight": round(b_per_w, 5),
            "lane_ops": per_lane,
            "rail_exp_base": rail_base,
            "weight_exp_base": w_base,
            "weight_exp_span": w_span,
            ("pj_per_op" if sp else "switched_cap_per_op"): {
                k: round(v, 4 if sp else 1) for k, v in energy.items()
            },
            "ops": ops,
            "netlist_output_mismatches": checks,
            "per_weight": {
                "dense_bf16": round(energy["dense_bf16"], 1),
                "dense_exact": round(energy["dense_exact"], 1),
                "railnet": round(rail_per_w, 1),
                "railnet_stage_a": round(a_per_w * energy["rail_a"], 1),
                "railnet_stage_b": round(b_per_w * energy["rail_b"], 1),
            },
            "railnet_vs_dense_exact": round(rail_per_w / energy["dense_exact"], 3),
            "railnet_vs_dense_bf16": round(rail_per_w / energy["dense_bf16"], 3),
        }
        results.append(row)
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "tensor",
                        "per_weight",
                        "railnet_vs_dense_exact",
                        "railnet_vs_dense_bf16",
                        "netlist_output_mismatches",
                    )
                }
            ),
            flush=True,
        )

    out = {
        "description": "Gate-level A/B of one weight's arithmetic: dense BF16 MAC (FP32 accumulate), dense exact "
        "MAC (32-bit block-fixed activations, wide integer accumulate) and RailNet (Stage A term "
        "adds + Stage B per-rail multiply-adds), synthesized to static CMOS gates and simulated on "
        "real Gemma 3 1B layer-0 weights, routes and activations.",
        "evidence_tier": (
            "cells and area MEASURED (Yosys, sky130_fd_sc_hd); switching SIMULATED (zero-delay, "
            "real operands, cell functions from the liberty); energy SIMULATED with the library's "
            "characterized internal power and pin capacitances by OpenSTA (pre-layout: no wires unless a "
            "wire-load model is named, no glitches). Excludes memories, weight/route fetch, clock."
            if sp
            else "gate counts MEASURED (Yosys synth, abc -g cmos3); switching SIMULATED (zero-delay, real "
            "operands); energy per weight MODELLED (switched capacitance: 2 units per driven gate input "
            "+ driver drains). Excludes memories, weight/route fetch, clock, glitches."
        ),
        "yosys": subprocess.run(
            [(sp.YOSYS if sp else YOSYS) or "yosys", "-V"], capture_output=True, text=True
        ).stdout.strip(),
        "gate_library": (
            f"{Path(a.liberty).name} (abc -liberty)"
            if sp
            else "abc -g cmos3 (NAND, NOR, AOI3, OAI3, NOT)"
        ),
        "widths": {
            "act": ACT_W,
            "stage_a_acc": ACC_W,
            "stage_b_acc": B_WIDE_W,
            "dense_exact_acc": DENSE_W,
            "shift_max": SHIFT_MAX,
            "rails": RAILS,
            "lanes": LANES,
        },
        "designs": (
            {
                k: {"cells": v["cells"], "area_um2": v["area_um2"], "cell_types": v["cell_types"]}
                for k, v in syn.items()
            }
            if sp
            else {
                k: {"transistors": v["transistors"], "gates": sims[k].gates} for k, v in syn.items()
            }
        ),
        **(
            {
                "sky130": {
                    "liberty": Path(a.liberty).name,
                    "period_ns": a.period_ns,
                    "wire_load": a.wire_load,
                    "sta": "OpenSTA in OpenROAD 2.0-12381 (litex-hub)",
                    "power": power,
                }
            }
            if sp
            else {}
        ),
        "model": a.model_dir,
        "prompt": a.prompt,
        "rows": results,
        "storage_bits_per_weight_per_token": {
            "dense": {
                "weight_read": 16,
                "accumulator": "one register per output, written every MAC",
            },
            "railnet": {
                "route_code_read": 11.39,
                "stage_a_accumulator_read_write": "2 x 48 bits per route term "
                "(SRAM read-modify-write)",
                "note": "the route code is read once for a batch of tokens; "
                "the accumulator traffic is per token",
            },
        },
        "logic_per_weight_per_cycle": logic_area(syn, results),
        "rail_count_energy": rail_count_energy(results),
        "models": model_projection(results),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
