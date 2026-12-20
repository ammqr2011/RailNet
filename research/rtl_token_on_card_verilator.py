"""Gemma3 1B decode steps run wholly by the card RTL: the layer sequencer's program.

The card's layer sequencer (hardware/rtl/layer_seq.py) runs a decode step's every float64
operation -- norms, rotary, the KV cache, attention with the sliding window, GELU, the
residual adds -- dispatches every linear on the card's own tiles itself (hardware/rtl/
layer_card.py: the driver's register writes for that layer, replayed), and ends with the
final norm and the LM head through the top-k unit. The host writes the token's embedding and
the position's rotary tables, starts the step, and reads back k (row id, value) words, from
which it takes its greedy token exactly (CardArgmax: the few rows within the error bound,
computed on the host). This runs that on the 12-tile exact card as it is placed (256 rails,
3 lanes, codebooks per pair of tiles, one rail memory, coded weight stream, registered route
terms and accumulator writes) plus the sequencer and a top-k unit, compiled by Verilator,
with Gemma3 1B's 256-rail compile and its LM head (research/lm_head_compile.py), and compares
each step with the host:

* the hidden state after the 26 layers and the final norm's output: the host's bits
  (``run_layers(..., backend="card")`` with the card's software model for the linears);
* the top-k words: ``Bf16wCardEmulator.lm_head_topk``'s ids and values exactly;
* the token certified from them: the host's own greedy token (``next_token``).

    python research/rtl_token_on_card_verilator.py [--ids 2,9259] [--k 8]
        -> results/rtl_token_on_card_verilator.json

A Qwen2 checkpoint (Qwen2.5-0.5B-Instruct: SiLU, q / k / v biases, one rotary table, the
LM head the tied embedding) runs the same way on ``LayerSeq(act="silu")`` with
``qwen2_program``; its head compiled with the model (``railnet compile --lm-head``):

    python research/rtl_token_on_card_verilator.py --artifact compiled_qwen \
        --head compiled_qwen --model model_data_qwen/model.safetensors --ids 785,6722 \
        --out results/rtl_token_on_card_verilator_qwen.json

Several sequences decoded together (a batched card, ``--ids`` one list a sequence, separated
by ``;``), on several layer units side by side (``--units``: ``LayerSeqArray``), their KV
caches in card memory (``--kv-in-card-memory``): each sequence's every step the host's,
decoded alone:

    python research/rtl_token_on_card_verilator.py --artifact compiled_qwen \
        --head compiled_qwen --model model_data_qwen/model.safetensors \
        --ids "785,6722;9707,13" --units 2 --kv-in-card-memory 8 --result-words 8 ...

SIMULATED (the RTL compiled by Verilator; card memory behind its port, 12 cycles away; no
PCIe link or board).
"""

from __future__ import annotations

import argparse
import hashlib
import functools
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _bits(x) -> int:
    return int(np.float64(x).view(np.uint64))


def _rope_tables(ctx, qwen: bool, pos: int) -> list:
    """The position's rotary tables, (vmem name, cos then sin): Gemma3's local and global,
    Qwen2's one."""
    from railnet.transformer import rope_cos_sin

    bases = (("rope", ctx.rope_base(0)),) if qwen else (
        ("rope_local", ctx.rope_local_base), ("rope_global", ctx.rope_global_base))  # fmt: skip
    out = []
    for key, base in bases:
        cos, sin = rope_cos_sin(np.array([pos]), ctx, base=base)
        out.append((key, np.concatenate([cos[0], sin[0]])))
    return out


def _load_head(directory: Path):
    """The LM head compiled for the card (``compile_model(..., lm_head=True)``)."""
    from railnet.artifacts.route_packing import load_route_ids
    from railnet.kernel import CompiledTensor

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["tensors"].values():
        if entry.get("status") == "PASS" and entry.get("role") == "lm_head":
            return CompiledTensor(
                str(directory / entry["artifact"]),
                None,
                tuple(entry["shape"]),
                route_ids_loader=functools.partial(load_route_ids, directory, entry),
            )
    raise FileNotFoundError(f"no compiled LM head in {directory}")


class _Stop(Exception):
    pass


def _bench(bridge, lay, model, ctx, args, report, save, qwen: bool = False) -> int:
    """Time ``--bench-cycles`` cycles of position 0's step, after its first million (its
    first norm and the start of its linears), in chunks of a million."""
    vec = [(lay.v["h"] + k, _bits(x)) for k, x in enumerate(model.embed([2])[0])]
    for key, table in _rope_tables(ctx, qwen, 0):
        vec += [(lay.v[key] + k, _bits(x)) for k, x in enumerate(table)]
    bridge.seq_write("host", vec)
    marks = []

    def tick(perf):
        marks.append((time.perf_counter(), perf["run"]))
        if perf["run"] >= 1_000_000 + args.bench_cycles:
            raise _Stop

    try:
        bridge.seq_run(0, progress=tick, every=1_000_000)
    except _Stop:
        pass
    (t_a, c_a), (t_b, c_b) = marks[0], marks[-1]
    # where the run stopped -- the same for any build of the same RTL: its counters, then
    # every vmem word (read a cycle each, the program running on)
    perf = bridge.seq_perf()
    vmem = np.array(bridge.seq_read(range(lay.vwords)), dtype=np.uint64)
    report["bench"] = {
        "threads": args.threads or 1,
        "unit_clock": args.unit_clock,
        "cycles": c_b - c_a,
        "s": round(t_b - t_a, 1),
        "kcycles_per_s": round((c_b - c_a) / (t_b - t_a) / 1e3, 1),
        "stopped_at": {k: int(v) for k, v in perf.items()},
        "vmem_sha1": hashlib.sha1(vmem.tobytes()).hexdigest(),
    }
    save()
    print(json.dumps(report["bench"]), flush=True)
    return 0  # the caller's finally closes the bridge


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--head", default=str(ROOT / "compiled_lmhead"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--ids", default="2,9259",
                    help="prompt token ids, one decode step each; several sequences decoded "
                    "together: a list each, separated by ';'")  # fmt: skip
    ap.add_argument(
        "--result-lanes",
        action="store_true",
        help="the card's results a stream a layer unit (result_lanes = units)",
    )
    ap.add_argument("--units", type=int, default=1,
                    help="layer units side by side (LayerSeqArray), the sequences shared out")  # fmt: skip
    ap.add_argument("--k", type=int, default=8, help="the card's top-k unit")
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "results" / "rtl_token_on_card_verilator.json"))
    ap.add_argument("--threads", type=int, default=None, help="the Verilated model's threads")
    ap.add_argument("--attn-lanes", type=int, default=1, help="the attention's lanes a head")
    ap.add_argument(
        "--layers",
        type=int,
        default=0,
        help="run the model's first N layers (then its final norm and LM head)"
        " on the host and the card alike; 0: all",
    )
    ap.add_argument(
        "--result-words", type=int, default=1, help="the card's results to its sequencer a beat"
    )
    ap.add_argument(
        "--prog-overlap",
        action="store_true",
        help="two codebook banks: each linear's loaded under the one before",
    )
    ap.add_argument(
        "--unit-clock",
        choices=("gated", "enable"),
        default="gated",
        help="the layer units stopped by a gated clock (Verilator then skips their logic) or"
        " by their enable (what is synthesized); the same cycles either way",
    )
    ap.add_argument(
        "--cb-side",
        type=int,
        default=0,
        help="two-term codebook words, a side table of this many third terms a codebook",
    )
    ap.add_argument("--resident-log2", type=int, default=27,
                    help="card memory of 2^N words (Gemma3 1B needs 73.1 M: 27; Qwen2.5-0.5B 26)")  # fmt: skip
    ap.add_argument("--bench-cycles", type=int, default=0,
                    help="only time this many cycles of the first step (no host reference)")  # fmt: skip
    ap.add_argument("--kv-in-card-memory", type=int, default=0, metavar="UNITS",
                    help="the KV cache in card memory on the weights' port (CardMemory), a "
                    "memory word of UNITS 512-bit units (at most the attention's lanes); 0: "
                    "the cache in the attention unit")  # fmt: skip
    args = ap.parse_args()
    seqs_ids = [[int(t) for t in part.split(",")] for part in args.ids.split(";")]
    B = len(seqs_ids)  # noqa: N806
    if len({len(x) for x in seqs_ids}) != 1:
        raise SystemExit("every sequence takes as many steps")
    if B > 1 and args.result_words < 2:
        raise SystemExit("a batched card takes its results on the wide stream: --result-words 8")
    ids = seqs_ids[0]
    K = int(args.k)

    from hardware.rtl.layer_card import dispatch_word, tab_word
    from hardware.rtl.layer_seq import (
        ROLES,
        Gemma3Layout,
        Qwen2Layout,
        gemma3_program,
        qwen2_program,
    )
    from hardware.rtl.verilator_sim import VerilatorBridge
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_lm_head import CardArgmax
    from railnet.runtime.pcie import TOPK_ID_W, RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel
    from railnet.transformer import GemmaContext, LlamaContext, Qwen3Context, rms_norm

    report: dict = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SIMULATED (card RTL with the layer sequencer, Verilator)",
        "prompt_ids": ids if B == 1 else seqs_ids,
        "topk": K,
        **({"sequences": B, "layer_units": args.units} if B > 1 else {}),
    }
    out = Path(args.out)

    def save():
        out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    model = RailNetModel.load(args.artifact, source_model=args.model)
    if args.layers:  # a shorter model, the same layers: Gemma3 1B's first N, then its head
        model.n_layers = min(args.layers, model.n_layers)
    ctx = model.ctx
    L = model.n_layers
    # Qwen2, Qwen3 and Llama run qwen2_program (SiLU, one rotary table; Qwen2's q / k / v
    # biases, Qwen3's head norms); Gemma3 gemma3_program. ("qwen" below: the former.)
    qwen = not isinstance(ctx, GemmaContext)
    qwen3 = isinstance(ctx, Qwen3Context)
    llama = isinstance(ctx, LlamaContext)
    family = "gemma3" if not qwen else ("qwen3" if qwen3 else ("llama" if llama else "qwen2"))
    report["model_family"] = family
    if qwen:  # (the module's first line names Gemma3, the run it was written for)
        what = {"qwen2": "q / k / v biases", "qwen3": "q / k head norms, no biases",
                "llama": "no biases"}[family]  # fmt: skip
        report["description"] = (
            f"{Path(args.model).parent.name} decode steps run wholly by the card RTL: "
            f"the layer sequencer's program ({family}: SiLU, {what}, one rotary table)."
        )
    # the card first: its build (Verilator, its C++ compile some GB) needs only the model's
    # shapes, before the host's reference holds the checkpoint and the LM head too
    inter = int(model._linears[0]["gate_proj"].out_features)
    head_id = L * len(ROLES)
    windows = [None if qwen else ctx.attn_window(b) for b in range(L)]
    if qwen:
        lay = Qwen2Layout(ctx.hidden, inter, ctx.heads, ctx.kv_heads, ctx.head_dim, L, topk=K,
                          biases=family == "qwen2", qk_norms=qwen3)  # fmt: skip
        prog = qwen2_program(lay, ctx.q_scale, head_id=head_id)
    else:
        lay = Gemma3Layout(ctx.hidden, inter, ctx.heads, ctx.kv_heads, ctx.head_dim, L, topk=K)
        prog = gemma3_program(lay, ctx.q_scale, windows, head_id=head_id)
    vdepth = 1 << max(10, (lay.vwords - 1).bit_length())
    wdepth = 1 << max(10, (lay.wwords - 1).bit_length())
    pdepth = 1 << max(6, (len(prog) - 1).bit_length())
    seq = dict(hidden=ctx.hidden, inter=inter, heads=ctx.heads, kv_heads=ctx.kv_heads,
               head_dim=ctx.head_dim, layers=L, n_max=max(2, len(ids)), vdepth=vdepth,
               wdepth=wdepth, pdepth=pdepth, ldepth=256,
               attn_lanes=args.attn_lanes, unit_clock=args.unit_clock, eps=ctx.eps,
               **({"act": "silu"} if qwen else {}),
               **({"units": args.units} if args.units > 1 else {}))  # fmt: skip
    card = dict(
        num_tiles=args.tiles,
        rails=256,
        datapath="bf16w",
        lanes=3,
        codebook_depth=8192,
        codebook_banks=2 if args.prog_overlap else 1,
        codebook_share=2,
        rail_share=True,
        route_w=13,
        route_code_short=10,
        route_code_groups=args.tiles // 4 if args.tiles % 4 == 0 else 1,
        term_reg=True,
        rmw_reg=True,
        fp16_rails=True,
        x_depth=8192,
        topk=K,
        prog_overlap=args.prog_overlap,
        result_words=args.result_words,
        **({"batch": B} if B > 1 else {}),
        **({"result_lanes": args.units} if args.result_lanes else {}),
        **({"cb_side": args.cb_side} if args.cb_side else {}),
    )
    if args.cb_side:
        report["cb_side"] = args.cb_side
    kv_memory = None
    if args.kv_in_card_memory:  # above the weights and programs (2^resident_log2 words)
        kv_memory = dict(word_w=512 * args.kv_in_card_memory, kv_base=1 << args.resident_log2,
                         windows=windows)  # fmt: skip
        report["kv_in_card_memory"] = {"word_bits": kv_memory["word_w"],
                                       "kv_base": kv_memory["kv_base"]}  # fmt: skip
    t0 = time.perf_counter()
    bridge = VerilatorBridge(
        resident_words=1 << args.resident_log2,
        layer_seq=seq,
        layer_tables=dict(ldepth=256, ddepth=4096, bdepth=1024),
        threads=args.threads,
        kv_memory=kv_memory,
        **card,
    )
    report["verilator_build_s"] = round(time.perf_counter() - t0, 1)
    report["sequencer"] = {**seq, "program_instructions": len(prog)}

    emu = Bf16wCardEmulator(args.model)
    model.attach_card(emu)
    head = _load_head(Path(args.head)) if Path(args.head).exists() else model.lm_head_linear()
    head_name = model._lm_head.name

    # the host: each step with the card's software model for the linears
    t0 = time.perf_counter()
    wants = []  # each sequence's, decoded alone
    for sq_ids in seqs_ids if not args.bench_cycles else []:
        caches: list = [None] * L
        want = []
        for pos, t in enumerate(sq_ids):
            h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
            hn = rms_norm(h[-1:], model._final_norm, ctx)[0]
            top_ids, top_vals = emu.lm_head_topk(head_name, hn[None], K)
            want.append(
                {
                    "h": h[0].copy(),
                    "hn": hn.copy(),
                    "token": int(model.next_token(h)),
                    "ids": top_ids[0],
                    "vals": top_vals[0],
                }
            )
        wants.append(want)
    report["host_s"] = round(time.perf_counter() - t0, 1)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        t0 = time.perf_counter()
        writes, bubbles, tab, offsets = [], [], [], []
        linears = [(model._linears[b][role], False) for b in range(L) for role in ROLES]
        linears.append((head, True))
        for compiled, _ in linears:
            drv.load_resident(compiled)
            compiled.release_route_ids()  # in card memory now; the host needs them no more
        for i, (compiled, topk) in enumerate(linears):
            # prog_overlap: the next linear's codebook loads under this one (after the LM
            # head, the next step's first linear)
            nxt = linears[(i + 1) % len(linears)][0] if args.prog_overlap else None
            d = drv.resident_dispatch(compiled, topk=topk, next_compiled=nxt)
            tab.append(tab_word(len(writes), len(d["writes"]), len(bubbles),
                                len(d["bubbles"]), d["beats"]))  # fmt: skip
            writes.extend(dispatch_word(o, v) for o, v in d["writes"])
            bubbles.extend(d["bubbles"])
            offsets.append(d["exp_offset"] & 0xFFFF)
        if args.prog_overlap:  # the first linear's codebook, before the first step
            for offset, value in drv.resident_preload(linears[0][0]):
                drv.write_csr(offset, value)
        words = sum(h["words"] for h in drv._resident.values())
        bridge.seq_write("t0", enumerate(tab))
        bridge.seq_write("t1", enumerate(writes))
        bridge.seq_write("t2", enumerate(bubbles))
        bridge.seq_write("l", enumerate(offsets))
        norms = []
        for b in range(L):
            for name in (*lay.norms, *(() if qwen else ("q_norm", "k_norm"))):
                w = model._norms[b][name]
                scale = (1.0 + w) if ctx.norm_offset != 0.0 else w
                norms += [(lay.w(b, name) + k, _bits(s))
                          for k, s in enumerate(np.asarray(scale, dtype=np.float64))]  # fmt: skip
            for role in lay.bias_roles if qwen else ():  # Qwen2's q / k / v biases
                bias = np.asarray(model._biases[b][role], np.float64)
                norms += [(lay.w(b, role) + k, _bits(x)) for k, x in enumerate(bias)]
        final = (1.0 + model._final_norm) if ctx.norm_offset != 0.0 else model._final_norm
        norms += [(lay.w(None, "final") + k, _bits(s))
                  for k, s in enumerate(np.asarray(final, dtype=np.float64))]  # fmt: skip
        bridge.seq_write("w", norms)
        bridge.seq_write("p", [(k, op.word()) for k, op in enumerate(prog)])
        report["prog_overlap"] = bool(args.prog_overlap)
        report["layers"] = L
        report["result_words"] = args.result_words
        report["unit_clock"] = args.unit_clock
        report["load"] = {
            "linears": len(tab),
            "card_memory_words": int(words),
            "dispatch_writes": len(writes),
            "bubbles": len(bubbles),
            "s": round(time.perf_counter() - t0, 1),
            "host_peak_rss_gb": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2
            ),
        }
        save()

        if args.bench_cycles:  # the simulation's speed: a step's first cycles, its linears
            return _bench(bridge, lay, model, ctx, args, report, save, qwen)
        argmax = CardArgmax(model._lm_head._rows, model._lm_head.fmt, k=K)
        steps = []
        vdepth_seq = seq["vdepth"]
        for pos in range(len(ids)):
            vec = []
            for sq in range(B):  # each sequence's embedding and rotary tables, in its vmem
                base = sq * vdepth_seq
                t = seqs_ids[sq][pos]
                vec += [(base + lay.v["h"] + k, _bits(x))
                        for k, x in enumerate(model.embed([t])[0])]  # fmt: skip
                for key, table in _rope_tables(ctx, qwen, pos):
                    vec += [(base + lay.v[key] + k, _bits(x)) for k, x in enumerate(table)]
            bridge.seq_write("host", vec)
            host_io = bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out
            mem0 = (bridge.dram_reads, bridge.dram_writes)
            t1 = time.perf_counter()
            cycles = bridge.seq_run(
                pos if B == 1 else [pos] * B,
                progress=lambda p, pos=pos: print(json.dumps({"pos": pos, "at": p}), flush=True),
                every=20_000_000,
            )  # where a step is, every 20 M cycles (about ten minutes)
            run_s = time.perf_counter() - t1
            perf = bridge.seq_perf()
            quiet = (
                bridge.csr_writes + bridge.csr_reads + bridge.beats_in + bridge.beats_out == host_io
            )
            for sq in range(B):
                base = sq * vdepth_seq
                h = np.array(
                    bridge.seq_read([base + lay.v["h"] + k for k in range(ctx.hidden)]), np.uint64
                )
                hf = np.array(
                    bridge.seq_read([base + lay.v["hf"] + k for k in range(ctx.hidden)]), np.uint64
                )
                top = bridge.seq_read([base + lay.v["top"] + k for k in range(2 * K + 1)])
                words_k = np.array(top[: 2 * K], dtype=np.uint64).astype(np.uint32)
                scale = int(np.array(top[2 * K], dtype=np.uint64).view(np.int64))
                filled = (words_k[0::2] >> 31).astype(bool)
                top_ids = (words_k[0::2] & ((1 << TOPK_ID_W) - 1)).astype(np.int64)[filled]
                top_vals = words_k[1::2].view(np.float32).astype(np.float64)[filled] * 2.0**scale
                w = wants[sq][pos]
                token = argmax.token(w["hn"], top_ids, top_vals)
                step = {
                    **({"sequence": sq} if B > 1 else {}),
                    "pos": pos,
                    "token_in": seqs_ids[sq][pos],
                    "card_cycles": int(cycles),
                    "linear_cycles": perf["lin"],
                    "layer_math_cycles": perf["run"] - perf["lin"],
                    "sim_s": round(run_s, 1),
                    "sim_kcycles_per_s": round(cycles / run_s / 1e3, 1),
                    "host_interface_quiet": bool(quiet),
                    "card_memory_reads": bridge.dram_reads - mem0[0],
                    "card_memory_writes": bridge.dram_writes - mem0[1],
                    "hidden_bits_equal": int(np.count_nonzero(h == w["h"].view(np.uint64))),
                    "final_norm_bits_equal": int(np.count_nonzero(hf == w["hn"].view(np.uint64))),
                    "of": int(ctx.hidden),
                    "topk_ids_equal": bool(np.array_equal(top_ids, w["ids"])),
                    "topk_values_equal": bool(np.array_equal(top_vals, w["vals"])),
                    "token_certified": token,
                    "host_token": w["token"],
                    "token_equal": token == w["token"],
                }
                steps.append(step)
                report["steps"] = steps
                print(json.dumps(step), flush=True)
                save()
    finally:
        bridge.close()
    report["all_exact"] = all(
        s["hidden_bits_equal"] == s["of"]
        and s["final_norm_bits_equal"] == s["of"]
        and s["topk_ids_equal"]
        and s["topk_values_equal"]
        and s["token_equal"]
        and s["host_interface_quiet"]
        for s in steps
    )
    save()
    print(json.dumps({k: v for k, v in report.items() if k != "steps"}, indent=1))
    return 0 if report["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
