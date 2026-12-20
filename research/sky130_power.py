"""Power from a real cell library: sky130 standard cells, real switching, OpenSTA.

The gate-level A/B (research/gate_level_energy_ab.py) counts switched capacitance in
generic CMOS gates and turns it into picojoules with one literature anchor. This replaces
both with a process's own numbers:

1. ``synthesize`` maps a combinational Amaranth component to the SkyWater 130 nm high
   density library (sky130_fd_sc_hd) with Yosys (``abc -liberty``), tie cells for
   constants and buffers for port aliases, so OpenSTA can read the netlist.
2. ``LibSim`` simulates that netlist, zero delay, on many operand vectors at once, each
   cell's output from the Boolean function its liberty entry gives; it counts every net's
   toggles and the vectors it is high in.
3. ``sta_power`` hands those counts to OpenSTA (``set_power_activity`` on every driver
   pin and input port, one operation a period of ``period_ns``; this OpenSTA takes the
   activity as transitions a second) and returns ``report_power``: the
   library's internal power tables, the pin capacitances' switching power (plus an
   optional wire-load model) and leakage, in watts. OpenSTA gives a net's switching power
   to the cell driving it, so the input ports' nets are added here: 1/2 C V^2 a toggle
   with the library's pin capacitances.

Energy per operation = (internal + switching) x the period. Evidence tier: SIMULATED
(switching on real operands) with a foundry cell library's characterized energies --
still zero-delay (no glitches) and before placement (no real wires unless a wire-load
model is asked for).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

# abc's -dont_use needs a newer Yosys than some systems carry: YoWASP's first (it reads only
# its working directory, so the library is copied there)
YOSYS = shutil.which("yowasp-yosys") or shutil.which("yosys")
DONT_USE = ("*probe*", "*lpflow*", "*clkdlybuf*", "*dlygate*", "*dlymetal*")


# ---------------------------------------------------------------------------------------
# liberty


def _block(text: str, start: int) -> str:
    """The brace block that opens at or after ``start``."""
    i = text.index("{", start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i : j + 1]
    raise ValueError("unbalanced liberty block")


def _to_python(func: str) -> str:
    """A liberty Boolean function as a Python expression over numpy bool arrays ``p[pin]``.
    Precedence: ! and ' highest, then ^, then & * and juxtaposition, then | +."""
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_\[\]]*|[!&*|+^()']|[01]", func)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def primary():
        t = take()
        if t == "(":
            e = or_()
            assert take() == ")"
        elif t == "!":
            e = f"(~{primary()})"
        elif t in ("0", "1"):
            e = f"_c{t}"
        else:
            e = f"p[{t!r}]"
        while peek() == "'":
            take()
            e = f"(~{e})"
        return e

    def xor_():
        e = primary()
        while peek() == "^":
            take()
            e = f"({e} ^ {primary()})"
        return e

    def and_():
        e = xor_()
        while peek() in ("&", "*") or (peek() is not None and peek() not in ("|", "+", ")")):
            if peek() in ("&", "*"):
                take()
            e = f"({e} & {xor_()})"
        return e

    def or_():
        e = and_()
        while peek() in ("|", "+"):
            take()
            e = f"({e} | {and_()})"
        return e

    out = or_()
    if pos != len(toks):
        raise ValueError(f"cannot parse liberty function {func!r}")
    return out


def liberty_voltage(lib: Path) -> float:
    m = re.search(r"nom_voltage\s*:\s*([0-9.]+)", Path(lib).read_text()[:20000])
    return float(m.group(1)) if m else 1.8


def liberty_cells(lib: Path, names) -> dict:
    """{cell: {"inputs": [...], "caps": {pin: pF}, "outputs": {pin: function}}} for ``names``."""
    text = Path(lib).read_text()
    out = {}
    for name in names:
        m = re.search(r'cell\s*\(\s*"?' + re.escape(name) + r'"?\s*\)', text)
        if not m:
            raise KeyError(f"{name} not in {lib}")
        body = _block(text, m.end())
        ins, outs, caps = [], {}, {}
        for pm in re.finditer(r'\bpin\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)', body):
            pb = _block(body, pm.end())
            d = re.search(r"direction\s*:\s*\"?(\w+)", pb)
            if not d:
                continue
            if d.group(1) == "input":
                ins.append(pm.group(1))
                c = re.search(r"\bcapacitance\s*:\s*([0-9.eE+-]+)", pb)
                caps[pm.group(1)] = float(c.group(1)) if c else 0.0
            elif d.group(1) == "output":
                f = re.search(r'function\s*:\s*"([^"]*)"', pb)
                if f is None:
                    raise ValueError(f"{name}.{pm.group(1)} has no function (sequential?)")
                outs[pm.group(1)] = f.group(1)
        out[name] = {"inputs": ins, "caps": caps, "outputs": outs}
    return out


# ---------------------------------------------------------------------------------------
# synthesis


def synthesize(comp, name: str, workdir: Path, lib: Path) -> dict:
    """``comp`` (combinational) mapped to the library's cells: the JSON netlist, the
    Verilog OpenSTA reads, and Yosys's area and cell counts."""
    from amaranth.back import rtlil

    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / f"{name}.il").write_text(rtlil.convert(comp, name="top"))
    local = workdir / Path(lib).name
    if not local.exists():
        shutil.copyfile(lib, local)
    lib = Path(local.name)
    dont = " ".join(f"-dont_use {d}" for d in DONT_USE)
    script = (
        f"read_liberty -lib {lib}; read_rtlil {name}.il; synth -flatten -top top; "
        f"abc -liberty {lib} {dont}; setundef -zero; "
        "hilomap -singleton -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO; "
        "splitnets; opt_clean -purge; insbuf -buf sky130_fd_sc_hd__buf_1 A X; "
        f"rename -enumerate; tee -o {name}.stat stat -liberty {lib}; "
        f"write_json {name}.json; write_verilog -noattr -noexpr -nohex -nodec {name}.v"
    )
    subprocess.run([YOSYS, "-q", "-p", script], check=True, cwd=workdir)
    stat = (workdir / f"{name}.stat").read_text()
    area = None
    m = re.search(r"Chip area for (?:top )?module '\\\\?top':\s*([0-9.]+)", stat)
    if m:
        area = float(m.group(1))
    v = workdir / f"{name}.v"  # OpenSTA's netlist reader takes no "signed"
    v.write_text(re.sub(r"\b(input|output|wire)\s+signed\b", r"\1", v.read_text()))
    net = json.loads((workdir / f"{name}.json").read_text())["modules"]["top"]
    cells = {}
    for c in net["cells"].values():
        cells[c["type"]] = cells.get(c["type"], 0) + 1
    return {
        "netlist": net,
        "verilog": workdir / f"{name}.v",
        "area_um2": area,
        "cells": sum(cells.values()),
        "cell_types": cells,
        "stat": stat,
    }


# ---------------------------------------------------------------------------------------
# simulation


class LibSim:
    """Zero-delay simulation of a mapped combinational netlist, cell functions from the
    liberty file; counts each net's toggles and high vectors across ``run`` calls."""

    def __init__(self, net: dict, lib: Path):
        self.ports = net["ports"]
        cells = net["cells"]
        types = sorted({c["type"] for c in cells.values()})
        info = liberty_cells(lib, types)
        self.funcs = {}
        for t, ci in info.items():
            self.funcs[t] = {
                pin: eval(f"lambda p, _c0, _c1: {_to_python(f)}")  # noqa: S307 - our parser's output
                for pin, f in ci["outputs"].items()
            }
        driver = {}
        self.cells = []
        for cname, c in cells.items():
            outs = info[c["type"]]["outputs"]
            ins = {
                p: c["connections"][p][0]
                for p in info[c["type"]]["inputs"]
                if p in c["connections"]
            }
            o = {p: c["connections"][p][0] for p in outs if p in c["connections"]}
            self.cells.append((cname, c["type"], ins, o))
            for p, b in o.items():
                if isinstance(b, int):
                    driver[b] = len(self.cells) - 1
        # topological order
        order, state = [], {}
        for start in range(len(self.cells)):
            stack = [(start, False)]
            while stack:
                i, done = stack.pop()
                if done:
                    state[i] = 2
                    order.append(i)
                    continue
                if state.get(i):
                    continue
                state[i] = 1
                stack.append((i, True))
                for b in self.cells[i][2].values():
                    if isinstance(b, int) and b in driver and not state.get(driver[b]):
                        stack.append((driver[b], False))
        self.order = order
        # every net a driver pin or input port bit drives, by bit id
        self.pin_of = {}
        for cname, _t, _ins, o in self.cells:
            for p, b in o.items():
                if isinstance(b, int):
                    self.pin_of[b] = f"{cname}/{p}"
        self.port_bit = {}
        for pname, p in self.ports.items():
            if p["direction"] == "input":
                for i, b in enumerate(p["bits"]):
                    if isinstance(b, int):
                        self.port_bit[b] = f"{pname}[{i}]" if len(p["bits"]) > 1 else pname
        # the capacitance (pF) each input port bit drives: OpenSTA gives switching power to
        # a net's driving cell, and a port's net has none in the design
        self.port_load = {}
        for _cname, t, ins, _o in self.cells:
            for p, b in ins.items():
                if isinstance(b, int) and b in self.port_bit:
                    self.port_load[b] = self.port_load.get(b, 0.0) + info[t]["caps"].get(p, 0.0)
        self.volts = liberty_voltage(lib)
        self.reset()

    def reset(self):
        self.toggles: dict = {}
        self.ones: dict = {}
        self.vectors = 0

    def run(self, inputs: dict, prev: dict | None):
        val: dict = {}
        n = next(iter(inputs.values())).shape[0]
        for name, p in self.ports.items():
            if p["direction"] == "input":
                bits = inputs[name]
                for i, b in enumerate(p["bits"]):
                    if isinstance(b, int):
                        val[b] = bits[:, i]
        c0, c1 = np.zeros(n, bool), np.ones(n, bool)
        const = {"0": c0, "1": c1, "x": c0, "z": c0}

        def get(b):
            return val[b] if isinstance(b, int) else const[b]

        for i in self.order:
            _cname, t, ins, o = self.cells[i]
            pins = {p: get(b) for p, b in ins.items()}
            for p, b in o.items():
                if isinstance(b, int):
                    val[b] = np.broadcast_to(self.funcs[t][p](pins, c0, c1), (n,))
        last = {}
        for b, v in val.items():
            tg = int(np.count_nonzero(v[1:] != v[:-1]))
            if prev is not None and b in prev:
                tg += int(v[0] != prev[b])
            self.toggles[b] = self.toggles.get(b, 0) + tg
            self.ones[b] = self.ones.get(b, 0) + int(np.count_nonzero(v))
            last[b] = v[-1]
        self.vectors += n
        outs = {}
        for name, p in self.ports.items():
            if p["direction"] == "output":
                outs[name] = np.stack([get(b) for b in p["bits"]], axis=1)
        return outs, 0.0, last


# ---------------------------------------------------------------------------------------
# OpenSTA


def find_sta() -> str | None:
    for c in (shutil.which("sta"), "/tmp/claude-0/s/112857926479/scratchpad/eda/env/bin/sta"):
        if c and Path(c).exists():
            return c
    return None


def sta_power(
    sim: LibSim,
    verilog: Path,
    lib: Path,
    period_ns: float = 10.0,
    wire_load: str | None = None,
    sta: str | None = None,
) -> dict:
    """OpenSTA's report_power for the activities ``sim`` counted (one operation a period)."""
    sta = sta or find_sta()
    if sta is None:
        raise FileNotFoundError("OpenSTA (sta) not found")
    n = max(1, sim.vectors)
    work = Path(tempfile.mkdtemp(prefix="sta_"))
    lines = []
    # this OpenSTA (2.0-12381) takes -activity as transitions a second: toggles a vector
    # over the period
    for b, tg in sim.toggles.items():
        act, duty = tg / n / (period_ns * 1e-9), sim.ones.get(b, 0) / n
        if b in sim.pin_of:
            lines.append(
                f"set_power_activity -pins {{{sim.pin_of[b]}}} -activity {act:.6g} -duty {duty:.6g}"
            )
        elif b in sim.port_bit:
            lines.append(
                f"set_power_activity -input_ports {{{sim.port_bit[b]}}} "
                f"-activity {act:.6g} -duty {duty:.6g}"
            )
    (work / "act.tcl").write_text("\n".join(lines) + "\n")
    tcl = [
        f"read_liberty {Path(lib).resolve()}",
        f"read_verilog {Path(verilog).resolve()}",
        "link_design top",
        f"create_clock -name clk -period {period_ns}",
    ]
    if wire_load:
        tcl.append(f"set_wire_load_model -name {wire_load}")
    tcl += [f"source {work / 'act.tcl'}", "report_power -digits 8", "exit"]
    (work / "run.tcl").write_text("\n".join(tcl) + "\n")
    r = subprocess.run(
        [sta, "-no_init", "-no_splash", "-exit", str(work / "run.tcl")],
        capture_output=True,
        text=True,
        timeout=3600,
    )
    out = r.stdout + r.stderr
    m = re.search(
        r"^Total\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)", out, re.M
    )
    if not m:
        raise RuntimeError(f"no power report from OpenSTA:\n{out[-3000:]}")
    internal, switching, leakage, total = (float(x) for x in m.groups())
    # the input ports' nets, which OpenSTA leaves out (no driver in the design): 1/2 C V^2 a
    # toggle with the library's input pin capacitances, as OpenSTA's switching power
    port_j = (
        sum(
            sim.toggles.get(b, 0) * 0.5 * c * 1e-12 * sim.volts**2 for b, c in sim.port_load.items()
        )
        / n
    )
    warnings = [ln for ln in out.splitlines() if "Warning" in ln or "Error" in ln][:10]
    shutil.rmtree(work, ignore_errors=True)
    to_pj = period_ns * 1e3  # W x ns = nJ; x 1e3 = pJ
    return {
        "watts": {"internal": internal, "switching": switching, "leakage": leakage, "total": total},
        "input_port_pj_per_op": round(port_j * 1e12, 6),
        "period_ns": period_ns,
        "wire_load": wire_load,
        "pj_per_op": {
            "dynamic": round((internal + switching) * to_pj + port_j * 1e12, 6),
            "internal": round(internal * to_pj, 6),
            "switching": round(switching * to_pj, 6),
            "leakage": round(leakage * to_pj, 6),
        },
        "vectors": n,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------------------
# flip-flops


_FF_NETLIST = """module ff(clk, d, en, y);
  input clk, d, en;
  output y;
  wire q, gclk;
  sky130_fd_sc_hd__dlclkp_1 g (.CLK(clk), .GATE(en), .GCLK(gclk));
  sky130_fd_sc_hd__dfxtp_1 r (.CLK(gclk), .D(d), .Q(q));
  sky130_fd_sc_hd__inv_1 i (.A(q), .Y(y));
endmodule
"""


_LATCH_NETLIST = _FF_NETLIST.replace(
    "sky130_fd_sc_hd__dfxtp_1 r (.CLK(gclk)", "sky130_fd_sc_hd__dlxtp_1 r (.GATE(gclk)"
)


def ff_energies(
    lib: Path, period_ns: float = 10.0, sta: str | None = None, storage: str = "flop"
) -> dict:
    """A flip-flop's energies from the library, by OpenSTA (pJ): ``clock`` -- a clocked
    cycle of a dfxtp_1 (its clock pin's internal energy, both edges, and its clock pin's
    capacitance charged and discharged); ``data`` -- a data toggle (the flop's internal
    energy for a D and Q change, and its D pin's capacitance); ``gate`` -- a dlclkp_1 clock
    gate's enabled cycle (its own energy; the gated clock's net is the flops' clock pins,
    in ``clock``); ``gate_off`` -- its cycle clocked but not enabled. ``storage="latch"``:
    the same for a dlxtp_1 latch (a latch-based register file: the written word's latches
    open for half a cycle), its enable pin in place of the clock pin. Q's load is the reader's, counted there. Measured at two data
    activities (a clock on a port: this OpenSTA takes activity a clock period)."""
    sta = sta or find_sta()
    work = Path(tempfile.mkdtemp(prefix="ff_"))
    (work / "ff.v").write_text(_FF_NETLIST if storage == "flop" else _LATCH_NETLIST)
    cell = "sky130_fd_sc_hd__dfxtp_1" if storage == "flop" else "sky130_fd_sc_hd__dlxtp_1"
    clk_pin = "CLK" if storage == "flop" else "GATE"
    lib = Path(lib).resolve()

    def run(act: float, en: float = 1.0) -> dict:
        tcl = [
            f"read_liberty {lib}",
            f"read_verilog {work / 'ff.v'}",
            "link_design ff",
            f"create_clock -name clk -period {period_ns} [get_ports clk]",
            f"set_power_activity -input_ports {{en}} -activity 0 -duty {en}",
            f"set_power_activity -input_ports {{d}} -activity {act} -duty 0.5",
            f"set_power_activity -pins {{r/Q}} -activity {act} -duty 0.5",
            "report_power -instances [get_cells {g r}] -digits 10",
            "exit",
        ]
        (work / "p.tcl").write_text("\n".join(tcl) + "\n")
        out = subprocess.run(
            [sta, "-no_init", "-no_splash", "-exit", str(work / "p.tcl")],
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
        rows = {}
        for ln in out.splitlines():
            f = ln.split()
            if len(f) == 5 and f[4] in ("g", "r"):
                rows[f[4]] = [float(x) for x in f[:4]]
        return rows

    lo, hi, off = run(0.0), run(0.5), run(0.0, en=0.0)
    to_pj = period_ns * 1e3
    cells = liberty_cells(lib, [cell])[cell]["caps"]
    v2 = liberty_voltage(lib) ** 2
    clock = lo["r"][0] * to_pj + cells.get(clk_pin, 0.0) * 1e-12 * v2 * 1e12  # two edges: C V^2
    data = (hi["r"][0] - lo["r"][0]) / 0.5 * to_pj + 0.5 * cells.get("D", 0.0) * v2
    # the gate's own (internal) energy: its gated clock's net is the flops' clock pins, which
    # ``clock`` counts
    gate = lo["g"][0] * to_pj
    gate_off = (off["g"][0] + off["g"][1]) * to_pj  # clocked, not enabled
    shutil.rmtree(work, ignore_errors=True)
    if not (1e-4 < data < 1.0 and 1e-4 < clock < 1.0):
        raise RuntimeError(f"implausible flip-flop energies: clock {clock} pJ, data {data} pJ")
    return {
        "clock_pj": round(clock, 6),
        "data_pj": round(data, 6),
        "gate_pj": round(gate, 6),
        "gate_off_pj": round(gate_off, 6),
        "cells": {"storage": cell, "gate": "sky130_fd_sc_hd__dlclkp_1"},
    }
