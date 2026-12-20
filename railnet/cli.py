"""RailNet CLI."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from railnet.compiler.compiler import DEFAULT_MAX_TERMS, DEFAULT_RAILS


def cmd_inspect(args):
    from railnet.models import get_adapter

    adapter = get_adapter(args.model)
    info = adapter.inspect(args.path)
    print(json.dumps(info, indent=2))


def cmd_compile(args):
    from railnet.compiler.model import compile_model

    manifest = compile_model(
        args.path,
        out_dir=args.out,
        dtype=args.dtype,
        rails=args.rails,
        max_terms=args.terms,
        max_iters=args.max_iters,
        only=args.only,
        limit=args.limit,
        resume=args.resume,
        mixed_precision=args.mixed_precision,
        exact_stop=False if args.exact_stop == "off" else args.exact_stop,
        refine_iters=args.refine_iters,
        jobs=args.jobs,
        lm_head=args.lm_head,
        rails_policy=getattr(args, "rails_policy", "energy"),
    )
    print(
        json.dumps(
            {
                "verdict": manifest["verdict"],
                "pass_count": manifest["pass_count"],
                "fail_count": manifest["fail_count"],
                "out_dir": args.out,
            },
            indent=2,
        )
    )


def cmd_verify(args):
    from railnet.artifacts import verify_checksum, verify_rnmodel

    p = Path(args.path)
    if p.suffix == ".rnmodel":
        from railnet.artifacts.rnmodel import RnModelFile, is_rnmodel_v2

        if is_rnmodel_v2(str(p)):
            try:
                rn = RnModelFile(str(p), verify=True)
            except ValueError as exc:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                return 1
            h = rn.header
            print(
                json.dumps(
                    {
                        "ok": True,
                        "format_version": h["version"],
                        "tensors": len(h["tensors"]),
                        "sections_verified": len(h["sections"]),
                        "self_contained": rn.self_contained,
                        "bytes": p.stat().st_size,
                    },
                    indent=2,
                )
            )
            return 0
        ok, info = verify_rnmodel(str(p))
        print(json.dumps({"ok": ok, "header": info}, indent=2))
        return 0 if ok else 1
    elif p.is_dir() or p.name == "manifest.json":
        from railnet.compiler.model import verify_compiled

        print(json.dumps(verify_compiled(str(p.parent if p.is_file() else p)), indent=2))
    else:
        ok, _data = verify_checksum(str(p))
        print(json.dumps({"ok": ok}, indent=2))


def cmd_run(args):
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(
        args.artifact, backend=args.backend, precision=args.precision, verify=not args.no_verify
    )
    logits = model.forward([int(t) for t in args.tokens.split(",")])
    import numpy as np

    print(json.dumps({"argmax": int(np.argmax(logits)), "vocab": int(logits.shape[0])}, indent=2))


def cmd_generate(args):
    from railnet.runtime.transformer import RailNetModel

    sampling: dict = {}  # greedy unless asked
    if args.temperature:
        if args.draft:
            raise SystemExit("--draft verifies greedy tokens: it takes no --temperature")
        sampling = {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "seed": args.seed,
        }
    elif args.top_k or args.top_p != 1.0:
        raise SystemExit("--top-k / --top-p sample: give a --temperature above 0")

    if args.card:
        # The INT8 card path: artifact is the source safetensors (norms, attention,
        # embedding, LM head on the host); every linear goes through the card's
        # exact integer arithmetic from the card image.
        model = RailNetModel.from_source(args.artifact)
        model.attach_card(args.card)
        out = model.generate(
            args.prompt, max_new_tokens=args.max_tokens, backend="card", **sampling
        )
        out["backend"] = "card emulator (INT8 W8A16, the card's exact integer results)"
    elif args.litepcie:
        # The exact card on a board: every linear of the compiled model loaded into the
        # card's memory and run there; the rest of the model on the host.
        from railnet.runtime.card_device import ExactCardDevice
        from railnet.runtime.card_dma import CardDmaBridge
        from railnet.runtime.litepcie_card import LitePCIeCardTransport
        from railnet.runtime.pcie import RailNetPCIeDriver

        model = RailNetModel.load(args.artifact, verify=not args.no_verify)
        dma0, dma1, csr = args.litepcie
        driver = RailNetPCIeDriver(
            bridge=CardDmaBridge(LitePCIeCardTransport.open(dma0, dma1, csr))
        )
        model.attach_card(ExactCardDevice(driver, model))
        out = model.generate(
            args.prompt, max_new_tokens=args.max_tokens, backend="card", **sampling
        )
        out["backend"] = "exact card over LitePCIe (BF16 weights; the CPU path's tokens)"
    else:
        model = RailNetModel.load(
            args.artifact, backend=args.backend, precision=args.precision, verify=not args.no_verify
        )
        if args.draft:
            from railnet.runtime.speculative import generate_speculative

            # guessed tokens verified in chunks: the exact kernel takes a chunk's rows for
            # about the price of one, and the tokens are generate()'s
            out = generate_speculative(
                model, args.prompt, max_new_tokens=args.max_tokens, backend="rail", draft=args.draft
            )
        else:
            out = model.generate(args.prompt, max_new_tokens=args.max_tokens, **sampling)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_benchmark(args):
    print("Benchmark: use benchmarks/ scripts + verification overlays. See docs/SPEC.md")


def cmd_cost(args):
    from railnet.analysis import compute_cost, representation_cost

    storage = representation_cost(args.path)
    storage.pop("per_tensor", None)
    compute = compute_cost(args.path, tokens=args.tokens)
    compute.pop("per_tensor", None)
    print(json.dumps({"storage": storage, "compute": compute}, indent=2))


def cmd_migrate(args):
    from railnet.artifacts.migrate import migrate_compiled_dir

    report = migrate_compiled_dir(
        args.path,
        source_model=args.source,
        check_source=not args.no_source_check,
        dry_run=args.dry_run,
        verbose=not args.quiet,
    )
    report.pop("per_tensor", None)
    print(json.dumps(report, indent=2))


def cmd_verify_source(args):
    from railnet.verification.source import verify_against_source, verify_rnmodel_against_source

    if Path(args.path).suffix == ".rnmodel":
        report = verify_rnmodel_against_source(args.path, args.source, verbose=not args.quiet)
    else:
        report = verify_against_source(args.path, args.source, verbose=not args.quiet)
    per_tensor = report.pop("per_tensor", None)
    if args.out and per_tensor is not None:
        report["per_tensor_written_to"] = args.out
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps({**report, "per_tensor": per_tensor}, indent=2), encoding="utf-8"
        )
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


def cmd_pack(args):
    from railnet.artifacts.rnmodel import pack_compiled_dir

    summary = pack_compiled_dir(
        args.path,
        args.out,
        source_model=args.source,
        include_embedding=args.include_embedding,
        include_tokenizer=not args.no_tokenizer,
        verbose=not args.quiet,
    )
    print(json.dumps(summary, indent=2))


def cmd_pack_card(args):
    from railnet.artifacts.card_image import pack_card_image

    summary = pack_card_image(
        args.model, args.out, per_row=not args.per_tensor, verbose=not args.quiet
    )
    print(json.dumps(summary, indent=2))


def cmd_info(args):
    from railnet.artifacts.reader import verify_rnmodel

    _ok, info = verify_rnmodel(args.path) if Path(args.path).suffix == ".rnmodel" else (False, {})
    print(json.dumps(info, indent=2))


# a small exact card for --sim: every feature of the card as placed, few tiles and rails
SIM_CARD = dict(
    num_tiles=4,
    rails=32,
    datapath="bf16w",
    lanes=3,
    codebook_depth=128,
    codebook_banks=1,
    codebook_share=2,
    rail_share=True,
    route_w=8,
    route_code_short=5,
    route_code_groups=2,
    term_reg=True,
    rmw_reg=True,
    overlap=True,
    resident_words=8192,
    x_depth=256,
)


def cmd_card_selftest(args):
    """Run railnet/runtime/card_selftest.py against a simulated card or a board."""
    from railnet.runtime.card_selftest import run_selftest
    from railnet.runtime.pcie import RailNetPCIeDriver

    card = dict(SIM_CARD, batch=args.batch)
    close = None
    if args.litepcie:
        from railnet.runtime.card_dma import CardDmaBridge
        from railnet.runtime.litepcie_card import LitePCIeCardTransport

        dma0, dma1, csr = args.litepcie
        bridge = CardDmaBridge(LitePCIeCardTransport.open(dma0, dma1, csr))
    elif args.sim == "verilator":
        # the simulated cards live in the repository's hardware/ tree, not in the package
        verilator = importlib.import_module("hardware.rtl.verilator_sim")
        bridge = verilator.VerilatorBridge(**card)
        close = bridge.close
    elif args.sim == "card-top":
        from railnet.runtime.card_dma import CardDmaBridge

        cosim = importlib.import_module("hardware.rtl.cosim")
        rtl = cosim.RtlSimBridge(
            card_top=True, weight_port="external", prog_port="external", dram_latency=12, **card
        )
        bridge, close = CardDmaBridge(cosim.RtlDmaTransport(rtl)), rtl.close
    else:
        cosim = importlib.import_module("hardware.rtl.cosim")
        bridge = cosim.RtlSimBridge(
            weight_port="external", prog_port="external", dram_latency=12, **card
        )
        close = bridge.close
    try:
        report = run_selftest(
            RailNetPCIeDriver(bridge=bridge), vectors=args.vectors, seed=args.seed
        )
    finally:
        if close is not None:
            close()
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0 if report["verdict"] == "PASS" else 1


def build_parser():
    p = argparse.ArgumentParser(prog="railnet")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect")
    s.add_argument("path")
    s.add_argument("--model", default="gemma3")
    s.set_defaults(func=cmd_inspect)
    s = sub.add_parser("compile")
    s.add_argument("path")
    s.add_argument("--model", default="gemma3")
    s.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "bf16", "fp16", "int8"),
        help="auto (default): the checkpoint's own float format (BF16 or F16); rails are "
        "values of that format",
    )
    s.add_argument(
        "--rails",
        type=int,
        default=DEFAULT_RAILS,
        help=f"rails per tensor (default {DEFAULT_RAILS}; the compile escalates if not lossless)",
    )
    s.add_argument(
        "--rails-policy",
        default="energy",
        choices=("fixed", "energy"),
        help="energy (default): tensors with rows shorter than 3,000 inputs start at 128 rails "
        "(less energy and a shorter Stage B on the card, CLM-113); fixed: every tensor starts "
        "at --rails, as compiles before 2026-12-09",
    )
    s.add_argument(
        "--terms",
        type=int,
        default=DEFAULT_MAX_TERMS,
        help=f"route terms allowed per weight (default {DEFAULT_MAX_TERMS})",
    )
    s.add_argument("--out", default="compiled")
    s.add_argument("--max-iters", type=int, default=300, help="basis-learning iteration cap")
    s.add_argument("--only", default=None, help="substring filter on tensor names")
    s.add_argument("--limit", type=int, default=None, help="compile at most N tensors")
    s.add_argument("--resume", action="store_true", help="skip tensors already in --out")
    s.add_argument(
        "--lm-head",
        action="store_true",
        help="also compile the LM head, for a card that runs it with its top-k unit "
        "(railnet/runtime/card_lm_head.py; the host's token either way)",
    )
    s.add_argument(
        "--mixed-precision",
        action="store_true",
        help="MLP roles (gate/up/down_proj) compile to int8, attention stays bf16 "
        "(overrides --dtype for MLP tensors; see docs/EXACTNESS.md)",
    )
    s.add_argument(
        "--exact-stop",
        choices=("best", "first", "off"),
        default="best",
        help="when basis learning stops (checked at power-of-two iterations against the "
        "exhaustive route search): 'best' (default) spends up to --refine-iters iterations "
        "keeping the exact basis with the fewest route terms per weight, and keeps searching "
        "up to --max-iters only if nothing is exact yet; 'first' returns the first exact basis "
        "(fastest, longer routes); 'off' runs every --max-iters iteration (the pre-2026-09-21 "
        "behavior)",
    )
    s.add_argument(
        "--refine-iters",
        type=int,
        default=None,
        help="iteration budget for --exact-stop best to shorten routes once the basis is "
        "exact (default 64); never limits the search for exactness itself",
    )
    s.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="compile this many tensors in parallel worker processes (output is identical "
        "to a serial run; use at most the number of physical cores)",
    )
    s.set_defaults(func=cmd_compile)
    s = sub.add_parser("verify")
    s.add_argument("path")
    s.set_defaults(func=cmd_verify)
    s = sub.add_parser("run")
    s.add_argument("artifact")
    s.add_argument("--tokens", default="1,2,3", help="comma-separated input token ids")
    s.add_argument("--backend", default="auto", help="rail linear kernel: auto, cpp, numba, numpy")
    s.add_argument(
        "--precision",
        default="fp64",
        help="kernel precision: fp64 (default; exact -- every backend is bit-identical to "
        "the numpy reference -- and the fastest) or fp32 (not exact: ~3e-5 max abs logit "
        "error on Gemma3 1B, and ~10x slower than fp64 on current Xeons; kept for "
        "comparison; ignored by the numpy backend, which is always float64)",
    )
    s.add_argument(
        "--no-verify",
        action="store_true",
        help=".rnmodel: open without hashing its sections and the referenced embedding "
        "(fast; run 'railnet verify' on the file once instead)",
    )
    s.set_defaults(func=cmd_run)
    s = sub.add_parser("generate")
    s.add_argument(
        "artifact", help="compiled dir / .rnmodel, or the source .safetensors with --card"
    )
    s.add_argument(
        "--card",
        default=None,
        help="card image (.rncard): run every linear through the card's INT8 arithmetic",
    )
    s.add_argument(
        "--litepcie",
        nargs=3,
        metavar=("DMA0", "DMA1", "CSR_CSV"),
        help="run every linear of the compiled model on the exact card on a board: the "
        "LitePCIe DMA channel devices and the SoC's csr.csv (as card-selftest)",
    )
    s.add_argument("--prompt", default="Hello")
    s.add_argument("--max-tokens", type=int, default=32)
    s.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 (default): greedy; above 0: sample, the same tokens on every machine for a "
        "--seed (railnet/runtime/sampling.py)",
    )
    s.add_argument("--top-k", type=int, default=0, help="sample from the k likeliest tokens")
    s.add_argument(
        "--top-p", type=float, default=1.0, help="sample from the likeliest tokens up to this mass"
    )
    s.add_argument("--seed", type=int, default=None, help="the sampler's seed")
    s.add_argument("--backend", default="auto", help="rail linear kernel: auto, cpp, numba, numpy")
    s.add_argument(
        "--precision",
        default="fp64",
        help="kernel precision: fp64 (default; exact -- every backend is bit-identical to "
        "the numpy reference -- and the fastest) or fp32 (not exact: ~3e-5 max abs logit "
        "error on Gemma3 1B, and ~10x slower than fp64 on current Xeons; kept for "
        "comparison; ignored by the numpy backend, which is always float64)",
    )
    s.add_argument(
        "--no-verify",
        action="store_true",
        help=".rnmodel: open without hashing its sections and the referenced embedding "
        "(fast; run 'railnet verify' on the file once instead)",
    )
    s.add_argument(
        "--draft",
        type=int,
        default=0,
        help="speculative decoding: guess this many tokens from the text so far and verify "
        "them together (same tokens as without; exact CPU path)",
    )
    s.set_defaults(func=cmd_generate)
    s = sub.add_parser("benchmark")
    s.add_argument("model", nargs="?")
    s.set_defaults(func=cmd_benchmark)
    s = sub.add_parser("cost", help="storage + compute cost of a compiled dir")
    s.add_argument("path")
    s.add_argument("--tokens", type=int, default=1)
    s.set_defaults(func=cmd_cost)
    s = sub.add_parser(
        "migrate",
        help="re-encode a legacy compiled dir (raw BF16 bit-pattern route ids) "
        "to compact bit-packed route indexing, in place and verified lossless",
    )
    s.add_argument("path", help="compiled artifact directory")
    s.add_argument(
        "--dry-run",
        action="store_true",
        help="run every check and report the savings without writing anything",
    )
    s.add_argument(
        "--source",
        default=None,
        help="path to the source .safetensors (the manifest records an absolute path "
        "from the compiling machine, which is usually wrong elsewhere)",
    )
    s.add_argument(
        "--no-source-check",
        action="store_true",
        help="skip re-verifying each tensor against the source checkpoint",
    )
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_migrate)
    s = sub.add_parser(
        "verify-source",
        help="decode every compiled weight and check it reconstructs the exact BF16 "
        "bit pattern in the source checkpoint (Tier 1 exactness, on-disk artifact)",
    )
    s.add_argument("path", help="compiled artifact directory")
    s.add_argument(
        "--source",
        default=None,
        help="path to the source .safetensors (defaults to the manifest's recorded "
        "path, then model_data/<name> beside the compiled dir)",
    )
    s.add_argument("--out", default=None, help="write the full per-tensor report to this JSON file")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_verify_source)
    s = sub.add_parser(
        "pack",
        help="pack a compiled directory into one binary .rnmodel file (format v2) that "
        "`railnet run` / `railnet generate` can load directly",
    )
    s.add_argument("path", help="compiled artifact directory")
    s.add_argument("--out", required=True, help="output .rnmodel path")
    s.add_argument("--source", default=None, help="source .safetensors (norms, embedding hash)")
    s.add_argument(
        "--include-embedding",
        action="store_true",
        help="copy the embedding into the file (fully self-contained, ~0.6 GB larger for "
        "Gemma3 1B); by default it is referenced and hash-checked at load",
    )
    s.add_argument("--no-tokenizer", action="store_true", help="do not embed tokenizer.json")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_pack)
    s = sub.add_parser(
        "pack-card",
        help="quantize + INT8-compile every linear into a card image for the RailNet card",
    )
    s.add_argument("model", help="source .safetensors")
    s.add_argument("--out", required=True, help="card image path (e.g. model.rncard)")
    s.add_argument(
        "--per-tensor",
        action="store_true",
        help="one int8 scale per tensor instead of per output row",
    )
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_pack_card)
    s = sub.add_parser(
        "card-selftest",
        help="check an exact card end to end against the golden model (a board or its RTL)",
    )
    s.add_argument(
        "--litepcie",
        nargs=3,
        metavar=("DMA0", "DMA1", "CSR_CSV"),
        help="a board: the LitePCIe DMA channel devices and the SoC's csr.csv",
    )
    s.add_argument(
        "--sim",
        choices=("rtl", "verilator", "card-top"),
        default="rtl",
        help="without --litepcie: the card's RTL in simulation (card-top: behind its clock "
        "crossing and DMA byte interface)",
    )
    s.add_argument("--batch", type=int, default=1, help="--sim: tokens per pass of the card")
    s.add_argument("--vectors", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--json", help="also write the report here")
    s.set_defaults(func=cmd_card_selftest)
    s = sub.add_parser("artifact")
    s.add_argument("sub")
    s.add_argument("path")
    s.set_defaults(func=cmd_info)
    s = sub.add_parser(
        "serve",
        help="an OpenAI-style HTTP API (/v1/completions, /v1/chat/completions) over a "
        "compiled model, requests batched together, each with the tokens it gets alone",
    )
    s.add_argument("artifact", help="compiled dir / .rnmodel")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--max-batch", type=int, default=8, help="sequences run together")
    s.add_argument(
        "--max-step-tokens",
        type=int,
        default=32,
        help="rows a step runs at most: decoding sequences first, prompts in what is left "
        "(bounds the wait for the next token while prompts come in)",
    )
    s.add_argument(
        "--prefix-cache-mb",
        type=float,
        default=1024,
        help="finished requests' KV caches kept for prompts that start with their tokens "
        "(a chat's next turn runs only what is new; 0: off)",
    )
    s.add_argument(
        "--prefix-cache-dir",
        default=None,
        help="also keep long prompts' KV caches here (a subdirectory per model and backend), "
        "for prompts that come back after a restart or after memory let them go",
    )
    s.add_argument(
        "--prefix-cache-disk-mb",
        type=float,
        default=8192,
        help="the most --prefix-cache-dir may hold (the least recently used go first)",
    )
    s.add_argument(
        "--kv-cache-mb",
        type=float,
        default=None,
        help="the memory running requests' KV caches may reach; a request waits until its "
        "cache at prompt + max_tokens fits (default: no bound)",
    )
    s.add_argument("--model-name", default=None, help="the name /v1/models reports")
    s.add_argument("--backend", default="auto", help="rail linear kernel: auto, cpp, numba, numpy")
    s.add_argument("--no-verify", action="store_true", help=".rnmodel: open without hashing")
    s.add_argument(
        "--litepcie",
        nargs=3,
        metavar=("DMA0", "DMA1", "CSR_CSV"),
        help="serve from the exact card on a board (as generate --litepcie): every linear of "
        "a step on the card, all the requests' rows together",
    )
    s.set_defaults(func=cmd_serve)
    s = sub.add_parser(
        "cache",
        help="what the user's cache holds (RAILNET_CACHE_DIR, else ~/.cache/railnet): parsed "
        "artifacts, checksum markers, the exact kernel's plans; --clear empties it",
    )
    s.add_argument(
        "--clear",
        nargs="?",
        const="all",
        choices=["all", "plans", "parsed", "verified", "digests"],
        help="remove everything (default) or one part; it is rebuilt as needed",
    )
    s.set_defaults(func=cmd_cache)
    s = sub.add_parser(
        "prove",
        help="greedy generation on the exact card emulator, with a receipt of every exact "
        "sum (docs/VERIFIABLE_INFERENCE.md)",
    )
    s.add_argument("model", help="the model's safetensors (BF16 or FP16 weights)")
    s.add_argument("prompt", help="text, or token ids with --ids")
    s.add_argument("--ids", action="store_true", help="the prompt is comma-separated token ids")
    s.add_argument("--max-new-tokens", type=int, default=16)
    s.add_argument("-o", "--out", required=True, help="where to write the receipt")
    s.set_defaults(func=cmd_prove)
    s = sub.add_parser(
        "receipt-key",
        help="a designated verifier's secret key for a model (one pass over its weights)",
    )
    s.add_argument("model")
    s.add_argument("-o", "--out", required=True, help="where to write the key (keep it secret)")
    s.set_defaults(func=cmd_receipt_key)
    s = sub.add_parser(
        "check-receipt",
        help="verify a receipt: with --key, no weight is read; without, public "
        "(Fiat-Shamir) mode, one pass over the weights",
    )
    s.add_argument("model")
    s.add_argument("receipt")
    s.add_argument("--key", default=None)
    s.set_defaults(func=cmd_check_receipt)
    return p


def cmd_serve(args):
    """Load the model, start the engine and the HTTP server, serve until interrupted."""
    import sys

    from railnet.runtime.serving import Engine
    from railnet.runtime.transformer import RailNetModel
    from railnet.serve import RailNetServer, serve

    model = RailNetModel.load(args.artifact, backend=args.backend, verify=not args.no_verify)
    try:
        tokenizer = model.get_tokenizer()
    except Exception:  # noqa: BLE001 - token-id prompts only
        tokenizer = None
    template, special = None, {}
    cfg_path = Path(args.artifact) / "tokenizer_config.json"
    for cand in (cfg_path, Path(model.source_model or ".").parent / "tokenizer_config.json"):
        if cand.is_file():
            tc = json.loads(cand.read_text(encoding="utf-8"))
            template = tc.get("chat_template")
            special = {k: tc[k] for k in ("bos_token", "eos_token") if isinstance(tc.get(k), str)}
            break
    name = args.model_name or (model.config.get("_name_or_path") or Path(args.artifact).name)
    backend = "rail"
    if args.litepcie:
        from railnet.runtime.card_device import ExactCardDevice
        from railnet.runtime.card_dma import CardDmaBridge
        from railnet.runtime.litepcie_card import LitePCIeCardTransport
        from railnet.runtime.pcie import RailNetPCIeDriver

        dma0, dma1, csr = args.litepcie
        driver = RailNetPCIeDriver(
            bridge=CardDmaBridge(LitePCIeCardTransport.open(dma0, dma1, csr))
        )
        model.attach_card(ExactCardDevice(driver, model))
        backend = "card"
    engine = Engine(
        model,
        backend=backend,
        max_batch=args.max_batch,
        max_step_tokens=args.max_step_tokens,
        prefix_cache_mb=args.prefix_cache_mb,
        kv_cache_mb=args.kv_cache_mb,
        prefix_cache_dir=args.prefix_cache_dir,
        prefix_cache_disk_mb=args.prefix_cache_disk_mb,
    )
    httpd = serve(
        RailNetServer(engine, tokenizer, name, chat_template=template, special_tokens=special),
        args.host,
        args.port,
    )
    host, port = httpd.server_address[:2]
    print(f"railnet serve: {name} on http://{host}:{port}/v1 (max batch {args.max_batch})")
    sys.stdout.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        engine.close()
    return 0


def cmd_cache(args):
    """The cache's parts and sizes; with --clear, remove them (each is rebuilt on use)."""
    import shutil

    from railnet.kernel import _cache_root

    root = _cache_root()
    if root is None:
        print(json.dumps({"cache": None, "note": "RAILNET_CACHE_DIR=0: no cache"}))
        return 0
    parts = ("parsed", "verified", "plans", "digests")

    def size(d: Path) -> tuple[int, int]:
        files = [f for f in d.rglob("*") if f.is_file()] if d.exists() else []
        return len(files), sum(f.stat().st_size for f in files)

    removed = []
    if args.clear:
        for name in parts if args.clear == "all" else (args.clear,):
            if (root / name).exists():
                shutil.rmtree(root / name, ignore_errors=True)
                removed.append(name)
    report: dict = {"cache": str(root), "parts": {}}
    for name in parts:
        n, b = size(root / name)
        report["parts"][name] = {"files": n, "mb": round(b / 2**20, 1)}
    report["total_mb"] = round(sum(v["mb"] for v in report["parts"].values()), 1)
    if args.clear:
        report["cleared"] = removed
    print(json.dumps(report, indent=2))
    return 0


def cmd_prove(args):
    """Prove a greedy generation: print its tokens, write its receipt."""
    from railnet.runtime.transformer import RailNetModel
    from railnet.verification import receipts

    model = RailNetModel.from_source(args.model)
    if args.ids:
        ids = [int(t) for t in args.prompt.split(",") if t.strip()]
    else:
        ids = model.get_tokenizer().encode(args.prompt).ids
    rc = receipts.prove(model, args.model, ids, args.max_new_tokens)
    blob = rc.to_bytes()
    Path(args.out).write_bytes(blob)
    report = {
        "tokens": rc.header["tokens"],
        "receipt": args.out,
        "bytes": len(blob),
        "sums": int(sum(a.size for a in rc.s_lo)),
        "commitment": rc.commitment().hex(),
    }
    try:
        report["text"] = model.get_tokenizer().decode(rc.header["tokens"])
    except Exception:
        pass
    print(json.dumps(report, indent=2))
    return 0


def cmd_receipt_key(args):
    from railnet.verification import receipts

    key = receipts.make_key(args.model)
    key.save(args.out)
    print(
        json.dumps(
            {
                "key": args.out,
                "tensors": len(key.linears),
                "bytes": key.nbytes(),
                "seconds": round(key.setup_seconds, 2),
            }
        )
    )
    return 0


def cmd_check_receipt(args):
    """Exit 0 if the receipt verifies, 1 (with the reason) if not."""
    from railnet.runtime.transformer import RailNetModel
    from railnet.verification import receipts

    key = receipts.VerifierKey.load(args.key) if args.key else None
    model = RailNetModel.from_source(args.model)
    try:
        rc = receipts.Receipt.load(args.receipt)
        v = receipts.verify(model, rc, key, None if key else args.model)
    except (receipts.VerificationError, ValueError) as e:
        print(json.dumps({"verified": False, "reason": str(e)}))
        return 1
    print(json.dumps({"verified": True, **v}, indent=2))
    return 0


def main():
    parser = build_parser()
    args = parser.parse_args()
    # Propagate a command's exit code so a failed verification fails a CI step
    # instead of exiting 0 with the failure only visible in stdout. Commands
    # that return None (the majority) exit 0 as before.
    raise SystemExit(args.func(args) or 0)


if __name__ == "__main__":
    main()
