"""Model-level compile orchestration.

Compiles every dense linear weight of a safetensors model into a RailNet
artifact directory:

    <out_dir>/
      manifest.json
      layers/layer_00/q_proj.json          # rails + routing table (+ sha256)
      layers/layer_00/q_proj.routeids.npy  # per-element route-id map: for
                                            # BF16, a compact per-tensor index
                                            # (0..K-1, K = distinct values used)
                                            # bit-packed at ceil(log2(K)) bits/
                                            # element, stored as a flat uint8
                                            # byte array -- see
                                            # railnet.artifacts.route_packing
                                            # and docs/research/
                                            # ENGINEERING_RESEARCH_2026-09-15.md.
                                            # For int8, still raw uint16
                                            # (already <=8 bits of real range).
      ...

Norm vectors and the (tied) embedding are NOT compiled — they are read back
from the source safetensors at runtime (spec: compression not claimed for
those). Their names are recorded in ``manifest["constants"]``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from railnet.artifacts.manifest import checksum_manifest, verify_checksum
from railnet.artifacts.route_packing import compact_remap, load_route_ids, pack_route_ids
from railnet.compiler.compiler import (
    DEFAULT_MAX_TERMS,
    DEFAULT_RAILS,
    FLOAT_RAIL_DTYPES,
    RailNetCompiler,
)
from railnet.compiler.acc_width import stage_a_acc_bits
from railnet.safetensors_reader import (
    FLOAT16_FORMATS,
    list_tensors,
    read_tensor_bits,
    tensor_metadata,
)

ATTN_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_ROLES = ("gate_proj", "up_proj", "down_proj")
# Rail counts the compile escalates through, above the requested one, until a tensor is
# lossless (at the default 256 rails and 3 terms Gemma3 1B never needs to).
RAIL_LADDER = (96, 128, 192, 256, 384, 512)
# rails_policy="energy": a tensor whose rows are shorter than this starts at SHORT_ROW_RAILS
# rails instead of the requested count (escalating as usual if not lossless). By energy a
# Stage B rail costs 7-8 Stage A route terms (CLM-112, results/gate_level_energy_ab.json):
# halving the rails halves the Stage B rails a row but adds ~0.25 terms a weight, which
# pays below K ~ 3,000 inputs (results/rail_choice_energy.json measures the crossing on
# real tensors of three models).
SHORT_ROW_RAILS = 128
SHORT_ROW_K = 3000
RAILS_POLICIES = ("fixed", "energy")
# How many times a parallel compile rebuilds a broken worker pool before giving up.
POOL_RESTARTS = 3


def _classify(name: str):
    """Return (layer_index, role) for a compilable linear, else None."""
    if not name.startswith("model.layers."):
        return None
    parts = name.split(".")
    try:
        layer = int(parts[2])
    except (IndexError, ValueError):
        return None
    sub = ".".join(parts[3:])
    for role in ATTN_ROLES:
        if sub == f"self_attn.{role}.weight":
            return layer, role
    for role in MLP_ROLES:
        if sub == f"mlp.{role}.weight":
            return layer, role
    return None


def _tensor_dir(out: Path, layer: int | None) -> Path:
    """Where a tensor's artifact and route map go: its layer's directory, or ``lm_head``."""
    return out / "lm_head" if layer is None else out / "layers" / f"layer_{layer:02d}"


def _flush_manifest(out: Path, manifest: dict, final: bool = False) -> Path:
    m = dict(manifest)
    m["pass_count"] = sum(1 for e in m["tensors"].values() if e.get("status") == "PASS")
    if not final:
        m["verdict"] = "INCOMPLETE"  # mid-compile snapshot
    m["checksum_sha256"] = checksum_manifest(m)
    man_path = out / "manifest.json"
    tmp = man_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    tmp.replace(man_path)
    return man_path


def _expected_route_bit_width(data: dict) -> int | None:
    """Bit width a compact-encoded route map should be packed at, or None
    for a legacy artifact (raw bit-pattern, one uint16 per weight)."""
    if data.get("metadata", {}).get("route_encoding") == "compact":
        from railnet.artifacts.route_packing import bits_for

        return bits_for(len(data["routes"]))
    return None


def _route_map_matches(data: dict, map_path: Path, shape: tuple) -> bool:
    """True iff the on-disk route map at `map_path` is a valid encoding of
    a tensor of this `shape`, in whichever format `data` declares."""
    n = 1
    for d in shape:
        n *= int(d)
    arr = np.load(map_path)
    bit_width = _expected_route_bit_width(data)
    if bit_width is None:
        return tuple(arr.shape) == tuple(shape)
    expected_bytes = (n * bit_width + 7) // 8
    return arr.ndim == 1 and arr.dtype == np.uint8 and arr.size == expected_bytes


def _compact_route_encoding(tensor) -> None:
    """Mutate a BF16 RailTensor in place: relabel its routes dict + route_ids
    from the raw 16-bit BF16 bit pattern to a compact 0..K-1 per-tensor index
    (K = number of distinct values this tensor actually uses).

    Lossless -- purely a storage re-encoding, no route/rail semantics change.
    See docs/research/ENGINEERING_RESEARCH_2026-09-15.md for the measured
    ~20% storage win this enables (route_ids can then be bit-packed at
    ceil(log2(K)) bits/element instead of a fixed 16).
    """
    compact_ids, remap_table = compact_remap(tensor.route_ids)
    tensor.routes = {
        int(compact_id): tensor.routes[int(raw_key)]
        for compact_id, raw_key in enumerate(remap_table)
    }
    tensor.route_ids = compact_ids.astype(np.int64, copy=False)
    tensor.metadata = dict(tensor.metadata)
    tensor.metadata["route_encoding"] = "compact"


def _write_artifact(path: Path, tensor) -> str:
    """Write a single compiled-tensor JSON with a canonical sha256, return the digest."""
    data = tensor.to_dict()
    data["shape"] = list(tensor.shape.dims)
    data["checksum_sha256"] = checksum_manifest(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)
    return data["checksum_sha256"]


def _compile_one(spec: dict) -> dict:
    """Compile one tensor through the rail-count escalation ladder.

    Top-level (picklable) so compile_model can run it in worker processes. It
    only computes; the caller writes artifacts. Returns the RailTensor (or None),
    the rail count used, the last error, and the progress lines it produced.
    """
    compiler = RailNetCompiler(model="generic", default_dtype=spec["dtype"])
    name, target_dtype = spec["name"], spec["target_dtype"]
    log: list[str] = []

    def say(msg: str) -> None:
        log.append(msg)
        if spec["verbose"]:
            print(msg, flush=True)

    raw, shape, fmt = read_tensor_bits(name, model_file=spec["src"])
    if fmt != spec["source_dtype"]:  # compile_model checks up front; never misread bits here
        raise ValueError(f"{name}: stored as {fmt}, expected {spec['source_dtype']}")
    say(f"[{spec['index'] + 1}/{spec['total']}] {name}  shape={tuple(shape)} dtype={target_dtype}")

    tensor = None
    rails = spec["rails"]
    used_rails = rails
    last_exc = ""

    if target_dtype == "int8":
        try:
            target_rails = 32 if rails > 64 else rails
            tensor = compiler.compile_tensor(
                raw, dtype="int8", rails=target_rails, max_terms=3, name=name, shape=tuple(shape)
            )
            used_rails = target_rails
        except Exception as exc:
            last_exc = str(exc)
    else:
        # Escalation ladder (BF16, FP16): retry at more rails (and more iters) until lossless.
        max_iters = spec["max_iters"]
        ladder = [(rails, max_iters), *[(r, max(max_iters, 60)) for r in RAIL_LADDER if r > rails]]
        for r, it in ladder:
            try:
                tensor = compiler.compile_tensor(
                    raw,
                    dtype=spec["dtype"],
                    rails=r,
                    max_terms=spec["max_terms"],
                    name=name,
                    shape=tuple(shape),
                    max_iters=it,
                    exact_stop=spec["exact_stop"],
                    refine_iters=spec["refine_iters"],
                )
                used_rails = r
                break
            except RuntimeError as exc:
                last_exc = str(exc)
                say(f"    rails={r}: {exc} — escalating")

    return {"tensor": tensor, "used_rails": used_rails, "error": last_exc, "log": log}


def _write_tensor(
    out: Path, art_path: Path, map_path: Path, tensor, spec: dict, used_rails: int
) -> dict:
    """Write one compiled tensor's route map + artifact; return its manifest entry."""
    assert tensor.route_ids is not None
    shape = tuple(tensor.shape.dims)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    route_bit_width = None
    acc = None
    if spec["target_dtype"] in FLOAT_RAIL_DTYPES:
        _compact_route_encoding(tensor)
        acc = stage_a_acc_bits(tensor.route_ids, tensor.routes, shape, rails=used_rails)
        packed_bytes, route_bit_width, packed_count = pack_route_ids(tensor.route_ids)
        assert packed_count == tensor.route_ids.size
        np.save(map_path, np.frombuffer(packed_bytes, dtype=np.uint8))
    else:
        np.save(map_path, tensor.route_ids.astype(np.uint16).reshape(shape))

    digest = _write_artifact(art_path, tensor)

    return {
        "status": "PASS",
        "layer": spec["layer"],
        "role": spec["role"],
        "dtype": spec["target_dtype"],
        "scale": float(getattr(tensor, "metadata", {}).get("scale", 1.0)),
        "shape": list(shape),
        "rails": used_rails,
        "artifact": str(art_path.relative_to(out)),
        "route_map": str(map_path.relative_to(out)),
        "route_bit_width": route_bit_width,
        "sha256": digest,
        # the Stage A accumulator width this tensor needs (railnet/compiler/acc_width.py)
        **({"acc_bits": acc["acc_bits"], "acc_max_terms": acc["max_terms"]} if acc else {}),
    }


def _start_rails(name: str, src, rails: int, policy: str) -> int:
    """The rail count a tensor's compile starts at under `policy` (see compile_model)."""
    if policy != "energy" or rails <= SHORT_ROW_RAILS:
        return rails
    shape = tensor_metadata(name, model_file=src)["shape"]
    return SHORT_ROW_RAILS if len(shape) == 2 and int(shape[1]) < SHORT_ROW_K else rails


def compile_model(
    safetensors_path: str,
    out_dir: str = "compiled",
    dtype: str = "auto",
    rails: int = DEFAULT_RAILS,
    max_terms: int = DEFAULT_MAX_TERMS,
    max_iters: int = 300,
    only: str | None = None,
    limit: int | None = None,
    config_path: str | None = None,
    tokenizer_path: str | None = None,
    resume: bool = False,
    verbose: bool = True,
    mixed_precision: bool = False,
    exact_stop: str | bool = "best",
    refine_iters: int | None = None,
    jobs: int = 1,
    lm_head: bool = False,
    rails_policy: str = "energy",
) -> dict:
    """Compile every dense linear of a safetensors model into `out_dir`.

    `rails_policy`: "energy" (default) starts a tensor with rows shorter than SHORT_ROW_K
    inputs at SHORT_ROW_RAILS -- less energy on the card (CLM-113), a shorter Stage B walk,
    half the rail accumulators, and the CPU path decodes as fast (SmolLM2-135M: 7.8-8.1 tok/s
    either way) -- and the others at `rails`; "fixed" starts every tensor at `rails` (the
    compiles before 2026-12-09). Either escalates until lossless.

    `lm_head`: the LM head too (``lm_head.weight``, or the tied embedding), for a card
    that runs it (railnet/runtime/card_lm_head.py); the host still reads its own copy.

    `jobs` > 1 compiles tensors in that many worker processes (the rail-basis
    search is single-threaded and dominates the cost). Workers only compute;
    this process writes every artifact and the manifest, so output is
    identical to a serial run -- the compiler is deterministic -- and
    `resume` works the same way.
    """
    if int(jobs) < 1:
        raise ValueError(f"jobs must be >= 1, got {jobs!r}")
    if rails_policy not in RAILS_POLICIES:
        raise ValueError(f"rails_policy must be one of {RAILS_POLICIES}, got {rails_policy!r}")
    src = Path(safetensors_path).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if config_path is None:
        guess = src.parent / "config.json"
        config_path = str(guess) if guess.exists() else None
    config = json.loads(Path(config_path).read_text()) if config_path else {}

    if tokenizer_path is None:
        guess = src.parent / "tokenizer.json"
        tokenizer_path = str(guess) if guess.exists() else None

    targets = []
    for name in list_tensors(model_file=src):
        hit = _classify(name)
        if hit is None:
            continue
        if only and only not in name:
            continue
        targets.append((name, *hit))
    targets.sort(key=lambda t: (t[1], t[2]))
    if limit is not None:
        targets = targets[:limit]
    if lm_head:
        names = set(list_tensors(model_file=src))
        head = "lm_head.weight" if "lm_head.weight" in names else "model.embed_tokens.weight"
        targets.append((head, None, "lm_head"))

    # Rails are values of the weights' own format, so the compile dtype is the
    # checkpoint's: a BF16 checkpoint compiled as fp16 (or the reverse) would be a
    # lossy conversion, not a lossless compile. "auto" takes the checkpoint's.
    formats = {tensor_metadata(t[0], model_file=src)["dtype"] for t in targets}
    unknown = formats - set(FLOAT16_FORMATS)
    if unknown:
        raise ValueError(f"{src}: linear weights stored as {sorted(unknown)}; expected BF16 or F16")
    source_dtypes = {FLOAT16_FORMATS[f] for f in formats}
    if len(source_dtypes) > 1:
        raise ValueError(f"{src}: linear weights mix formats {sorted(formats)}")
    source_dtype = next(iter(source_dtypes), "bf16")
    if dtype == "auto":
        dtype = source_dtype
    if dtype in FLOAT_RAIL_DTYPES and dtype != source_dtype:
        raise ValueError(
            f"{src} stores its linear weights as {source_dtype}; compile it with "
            f"dtype={source_dtype!r} (or 'auto'), not {dtype!r}"
        )
    if (mixed_precision or dtype == "int8") and source_dtype != "bf16":
        raise NotImplementedError("int8 and mixed-precision compiles take BF16 checkpoints")

    all_tensors = set(list_tensors(model_file=src))
    lm_head_entry = "lm_head.weight" if "lm_head.weight" in all_tensors else "tied_to_embedding"

    manifest: dict = {
        "model": config.get("model_type", "generic"),
        "dtype": "mixed" if mixed_precision else dtype,
        "mixed_precision": bool(mixed_precision),
        "policy": {"mlp": "int8", "attn": dtype} if mixed_precision else None,
        "config": config,
        "source_model": str(src),
        "tokenizer": tokenizer_path,
        "num_hidden_layers": config.get("num_hidden_layers"),
        "compiler": {
            "rails": rails,
            "rails_policy": rails_policy,
            **(
                {"short_row_k": SHORT_ROW_K, "short_row_rails": SHORT_ROW_RAILS}
                if rails_policy == "energy"
                else {}
            ),
            "max_terms": max_terms,
            "exact_stop": exact_stop,
            "refine_iters": refine_iters,
        },
        "runtime_weight_array": "ABSENT",
        "tensors": {},
        "constants": {
            "norm_suffixes": [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "self_attn.q_norm",
                "self_attn.k_norm",
            ],
            "final_norm": "model.norm.weight",
            "embedding": "model.embed_tokens.weight",
            "lm_head": lm_head_entry,
            "strategy": "read from source_model at runtime (not compiled)",
        },
    }

    failed = []
    pending = []
    for i, (name, layer, role) in enumerate(targets):
        art_path = _tensor_dir(out, layer) / f"{role}.json"
        map_path = _tensor_dir(out, layer) / f"{role}.routeids.npy"

        if resume and art_path.exists() and map_path.exists():
            ok_art, data = verify_checksum(str(art_path))
            if ok_art and _route_map_matches(data, map_path, tuple(data.get("shape", ()))):
                manifest["tensors"][name] = {
                    "status": "PASS",
                    "layer": layer,
                    "role": role,
                    "dtype": data.get("dtype", dtype),
                    "scale": float(data.get("scale", 1.0)),
                    "shape": list(data["shape"]),
                    "rails": int(data.get("rail_count", rails)),
                    "artifact": str(art_path.relative_to(out)),
                    "route_map": str(map_path.relative_to(out)),
                    "route_bit_width": _expected_route_bit_width(data),
                    "sha256": data["checksum_sha256"],
                }
                if data.get("dtype", dtype) in FLOAT_RAIL_DTYPES:  # as _write_tensor records it
                    entry = manifest["tensors"][name]
                    acc = stage_a_acc_bits(
                        load_route_ids(out, entry),
                        data["routes"],
                        tuple(data["shape"]),
                        rails=int(data.get("rail_count", rails)),
                    )
                    entry.update({"acc_bits": acc["acc_bits"], "acc_max_terms": acc["max_terms"]})
                if verbose:
                    print(f"[{i + 1}/{len(targets)}] {name}  (resumed)", flush=True)
                continue

        is_mlp = role in MLP_ROLES
        pending.append(
            {
                "index": i,
                "total": len(targets),
                "src": str(src),
                "name": name,
                "layer": layer,
                "role": role,
                "target_dtype": "int8" if (mixed_precision and is_mlp) else dtype,
                "dtype": dtype,
                "source_dtype": source_dtype,
                "rails": _start_rails(name, src, rails, rails_policy),
                "max_terms": max_terms,
                "max_iters": max_iters,
                "exact_stop": exact_stop,
                "refine_iters": refine_iters,
                "verbose": verbose and jobs == 1,
            }
        )

    def _store(spec: dict, result: dict) -> None:
        name = spec["name"]
        if verbose and jobs > 1:
            for line in result["log"]:
                print(line, flush=True)
        tensor = result["tensor"]
        if tensor is None:
            failed.append((name, result["error"]))
            manifest["tensors"][name] = {"status": "FAILED", "error": result["error"]}
            if verbose:
                print(f"    FAILED: {result['error']}", flush=True)
            return
        layer_dir = _tensor_dir(out, spec["layer"])
        manifest["tensors"][name] = _write_tensor(
            out,
            layer_dir / f"{spec['role']}.json",
            layer_dir / f"{spec['role']}.routeids.npy",
            tensor,
            spec,
            result["used_rails"],
        )

    # Build (if stale) and load the native library here, once: the learner's greedy
    # router runs in it, and worker processes must find it built rather than race to
    # rebuild it. Without a compiler the learner uses its numpy router (same results).
    try:
        from railnet.csrc.builder import get_native_kernel

        get_native_kernel()
    except Exception:
        pass

    stored = 0
    if jobs == 1:
        for spec in pending:
            _store(spec, _compile_one(spec))
            stored += 1
            if stored % 10 == 0:
                _flush_manifest(out, manifest)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from concurrent.futures.process import BrokenProcessPool

        # A worker that dies abruptly (OOM killer, killed by hand to free
        # memory) breaks the whole pool and fails every pending future. The
        # tensors already stored are safe, so rebuild the pool for the rest
        # instead of throwing away a multi-hour run.
        remaining = list(pending)
        restarts = 0
        while remaining:
            broken = False
            with ProcessPoolExecutor(max_workers=int(jobs)) as pool:
                futures = {pool.submit(_compile_one, spec): spec for spec in remaining}
                for fut in as_completed(futures):
                    # pop: a finished future keeps its result -- a compiled tensor with
                    # its route ids, 8 bytes a weight -- for as long as anything holds the
                    # future; the dict held every one until the pool closed (13.6 GB of
                    # them twenty tensors into Mistral 7B's layers).
                    spec = futures.pop(fut)
                    try:
                        result = fut.result()
                    except BrokenProcessPool:
                        broken = True
                        continue
                    finally:
                        del fut
                    _store(spec, result)
                    del result
                    remaining.remove(spec)
                    stored += 1
                    # Flush often: a parallel run is long, and --resume rebuilds
                    # the manifest from whatever artifacts are already on disk.
                    if stored % 5 == 0:
                        _flush_manifest(out, manifest)
            if not broken:
                break
            _flush_manifest(out, manifest)
            restarts += 1
            if restarts > POOL_RESTARTS:
                raise RuntimeError(
                    f"worker pool broke {restarts} times; {stored} tensors stored, "
                    f"{len(remaining)} left -- rerun with --resume"
                )
            if verbose:
                print(
                    f"    worker pool broke (worker died); restarting for "
                    f"{len(remaining)} remaining tensors ({restarts}/{POOL_RESTARTS})",
                    flush=True,
                )

    manifest["pass_count"] = sum(
        1 for e in manifest["tensors"].values() if e.get("status") == "PASS"
    )
    manifest["fail_count"] = len(failed)
    manifest["verdict"] = "PASS" if not failed and targets else "INCOMPLETE"
    widths = [e["acc_bits"] for e in manifest["tensors"].values() if "acc_bits" in e]
    if (
        widths
    ):  # the widest Stage A accumulator any tensor needs (a card narrower than this is refused)
        manifest["acc_bits_max"] = max(widths)
    man_path = _flush_manifest(out, manifest, final=True)

    if verbose:
        print(
            f"\n{manifest['pass_count']}/{len(targets)} tensors compiled "
            f"-> {man_path}  verdict={manifest['verdict']}",
            flush=True,
        )
    return manifest


def verify_compiled(compiled_dir: str) -> dict:
    """Structural check of a compiled artifact directory.

    Confirms the manifest checksum, every PASS tensor's artifact checksum, that
    each route-id map exists with the declared shape, and that no rail route
    references a rail id outside the table.
    """
    out = Path(compiled_dir)
    man_path = out / "manifest.json"
    if not man_path.exists():
        return {"ok": False, "error": f"no manifest.json in {out}"}

    ok_manifest, manifest = verify_checksum(str(man_path))
    problems: list[str] = []
    if not ok_manifest:
        problems.append("manifest checksum mismatch")

    checked = 0
    for name, entry in manifest.get("tensors", {}).items():
        if entry.get("status") != "PASS":
            continue
        art = out / entry["artifact"]
        mp = out / entry["route_map"]
        if not art.exists():
            problems.append(f"{name}: missing artifact {entry['artifact']}")
            continue
        if not mp.exists():
            problems.append(f"{name}: missing route map {entry['route_map']}")
            continue
        ok_art, data = verify_checksum(str(art))
        if not ok_art:
            problems.append(f"{name}: artifact checksum mismatch")
            continue
        if not _route_map_matches(data, mp, tuple(entry["shape"])):
            problems.append(
                f"{name}: route map at {entry['route_map']} does not match manifest shape "
                f"{tuple(entry['shape'])} for its declared encoding"
            )
        rail_count = int(data["rail_count"])
        for terms in data["routes"].values():
            for rid, _sign in terms:
                if not 0 <= int(rid) < rail_count:
                    problems.append(
                        f"{name}: route references rail id {rid} (rail_count={rail_count})"
                    )
                    break
        checked += 1

    return {
        "ok": not problems,
        "compiled_dir": str(out),
        "verdict": manifest.get("verdict"),
        "tensors_checked": checked,
        "pass_count": manifest.get("pass_count"),
        "problems": problems,
    }
