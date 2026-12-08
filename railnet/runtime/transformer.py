"""Transformer runtime — loads a compiled RailNet artifact and runs an
exact forward / greedy generation.

No dense weight array is ever materialized on the rail path: linear layers run
through the bit-pattern-indexed rail kernel; norms and the tied embedding are
read row by row from the source safetensors (spec: not compiled, not claimed).

A ``"dense"`` backend (streaming the original weights from the safetensors) is
provided purely as the verification reference — it is never used for inference.
"""

from __future__ import annotations

import ctypes
import functools
import json
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

from railnet.embedding import MmapRowLookup, _bits_to_f64
from railnet.kernel import CompiledTensor, rail_linear
from railnet.safetensors_reader import read_tensor_bits
from railnet.transformer import (
    Segments,
    block_forward,
    create_context,
    rms_norm,
)

_ATTN_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj")


def _weight_name(layer: int, role: str) -> str:
    kind = "self_attn" if role in _ATTN_ROLES else "mlp"
    return f"model.layers.{layer}.{kind}.{role}.weight"


class _LazyLinearsList(list):
    """A sequence of layer-linear dicts loaded on demand.

    Avoids unpacking hundreds of millions of bit-packed route IDs upfront
    during model load. Layers are cached once loaded.
    """

    def __init__(self, loader, n_layers: int):
        super().__init__([None] * n_layers)
        self._loader = loader
        self._n_layers = n_layers
        # keep at most this many layers loaded (None: every layer once loaded). A model
        # larger than memory streams its layers: each forward loads them again.
        self.keep: int | None = None
        self._order: list[int] = []
        # a background plan builder (RailNetModel.build_plans_ahead) loads layers too
        self._lock = threading.Lock()

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._n_layers))]
        if index < 0:
            index += self._n_layers
        if not (0 <= index < self._n_layers):
            raise IndexError(f"layer index {index} out of range (0..{self._n_layers - 1})")
        val = super().__getitem__(index)
        if val is None:
            with self._lock:
                val = super().__getitem__(index)
                if val is None:
                    if self.keep is not None:
                        while len(self._order) >= max(1, self.keep):
                            super().__setitem__(self._order.pop(0), None)
                        _trim_heap()
                    val = self._loader(index)
                    super().__setitem__(index, val)
                    if self.keep is not None:
                        self._order.append(index)
        return val

    def __iter__(self):
        for i in range(self._n_layers):
            yield self[i]

    def __len__(self):
        return self._n_layers

    def __repr__(self):
        loaded = sum(1 for x in super().__iter__() if x is not None)
        return f"<LazyLinearsList: {loaded}/{self._n_layers} layers loaded>"


def _trim_heap() -> None:
    """Return freed heap memory to the system (glibc's malloc_trim; nothing elsewhere). The
    allocator keeps freed blocks of a size it has seen -- a layer's route ids, 2-16 MB
    each, let go once its v3 plans are built -- and the process would hold them (0.7 GB
    on Gemma3 1B)."""
    fn = _trim_heap.__dict__.get("fn", 0)
    if fn == 0:
        fn = None
        if sys.platform.startswith("linux"):
            try:
                fn = ctypes.CDLL("libc.so.6").malloc_trim
                fn.argtypes, fn.restype = [ctypes.c_size_t], ctypes.c_int
            except (OSError, AttributeError):
                fn = None
        _trim_heap.__dict__["fn"] = fn
    if fn is not None:
        fn(0)


def _route_plan_source(artifact_digest: str, route_map) -> str:
    """What a compiled directory's tensor's v3 plan is derived from: its artifact's and its
    route map's SHA-256."""
    from railnet.runtime.plan_cache import file_digest

    return f"dir:{artifact_digest}:{file_digest(route_map)}"


class RailNetModel:
    def __init__(
        self,
        manifest: dict,
        compiled_dir: Path,
        device=None,
        backend: str = "auto",
        precision: str = "fp64",
        rnmodel=None,
        lazy: bool = True,
    ):
        from railnet.blas import use_blas_threads

        # the host's small products on one BLAS thread (RAILNET_BLAS_THREADS): OpenBLAS on
        # every core collapses when any core is busy -- this model's own background
        # threads included -- and splits a prefill differently by core count
        use_blas_threads()
        self.manifest = manifest
        self.compiled_dir = Path(compiled_dir)
        # A railnet.artifacts.rnmodel.RnModelFile when running from a single
        # .rnmodel file; None for a compiled directory.
        self._rn = rnmodel
        self.device = device
        self.backend = backend
        self.precision = precision

        self.config = manifest.get("config") or {}
        if not self.config:
            raise ValueError(
                "compiled manifest has no 'config' — recompile with "
                "railnet.compiler.model.compile_model"
            )
        self.ctx = create_context(self.config)
        self.n_layers = int(
            manifest.get("num_hidden_layers") or self.config.get("num_hidden_layers", 0)
        )

        self.source_model = self._resolve(manifest.get("source_model"))
        source_found = self.source_model is not None and self.source_model.exists()
        if not source_found:
            self.source_model = None
            if rnmodel is None or not rnmodel.self_contained:
                raise FileNotFoundError(
                    f"source safetensors not found ({manifest.get('source_model')!r}); "
                    "norms + embedding are read from it at runtime"
                    + (" (or pack the .rnmodel with --include-embedding)" if rnmodel else "")
                )
        self.tokenizer_path = self._resolve(manifest.get("tokenizer"))

        consts = manifest.get("constants", {})
        emb_name = consts.get("embedding", "model.embed_tokens.weight")
        self._emb = self._row_lookup(emb_name)

        # Handle tied vs untied lm_head
        lm_head_name = consts.get("lm_head")
        if lm_head_name and lm_head_name not in ("tied_to_embedding", emb_name):
            try:
                self._lm_head = self._row_lookup(lm_head_name)
            except Exception:
                self._lm_head = self._emb
        else:
            self._lm_head = self._emb

        final_norm_name = consts.get("final_norm", "model.norm.weight")
        self._final_norm = self._raw_f64(final_norm_name)
        self._norms: list[dict] = [self._load_layer_norms(b) for b in range(self.n_layers)]
        self._biases: list[dict] = [self._load_layer_biases(b) for b in range(self.n_layers)]
        self._linears: list[dict] = (
            _LazyLinearsList(self._load_layer_linears, self.n_layers)
            if lazy
            else [self._load_layer_linears(b) for b in range(self.n_layers)]
        )
        self._dense_cache: dict[str, tuple[np.ndarray, tuple, str]] = {}
        # memory-tight full-model runs: stream reference weights, and use the
        # non-prepared rail kernel (no ~12 GB of cached gather indices).
        self.lean = False
        self._plan_thread: threading.Thread | None = None
        self.plan_error: BaseException | None = None

    def stream_layers(self, keep: int = 1) -> None:
        """Run a model larger than memory: no v3 plans and reference weights read per use
        (``lean``), and at most ``keep`` layers' compiled linears held at a time -- a forward
        loads each layer again. Same bits; slower. Needs the lazy loader (the default)."""
        self.lean = True
        if not isinstance(self._linears, _LazyLinearsList):
            raise ValueError("stream_layers needs RailNetModel.load(..., lazy=True)")
        self._linears.keep = keep
        self._dense_cache.clear()

    # ---- construction helpers ----------------------------------------

    def _resolve(self, p: str | None) -> Path | None:
        if not p:
            return None
        cand = Path(p)
        # Only a rooted path that exists is taken as given. A bare relative path
        # goes through the bases below, so compiled_dir wins over whatever
        # happens to sit in the current working directory.
        if cand.anchor and cand.exists():
            return cand
        # A manifest compiled on another machine records that machine's paths:
        # this repo's compiled/manifest.json still points at /Volumes/SSD/...
        # from a macOS host, which made the Gemma3 reproduction unrunnable
        # anywhere else. Fall back to the file's name in the usual locations.
        #
        # `anchor`, not `is_absolute()`: on Windows a POSIX path like
        # "/Volumes/SSD/x" is NOT absolute (no drive letter) yet it is rooted,
        # and joining a rooted path onto a base silently discards the base.
        rels = [Path(cand.name)]
        if not cand.anchor:
            rels.insert(0, cand)
        for base in (
            self.compiled_dir,
            self.compiled_dir.parent,
            self.compiled_dir.parent / "model_data",
            Path.cwd(),
            Path.cwd() / "model_data",
        ):
            for rel in rels:
                if (base / rel).exists():
                    return (base / rel).resolve()
        return cand

    def _raw_f64(self, name: str) -> np.ndarray:
        """A small non-compiled tensor's values (float64), decoded in its own format
        (BF16 or FP16): from the .rnmodel if it carries it, else from the source
        safetensors. KeyError if absent."""
        if self._rn is not None and self._rn.has_raw(name):
            return _bits_to_f64(self._rn.raw_bits(name), self._rn.raw_format(name))
        if self.source_model is None:
            raise KeyError(name)
        bits, _shape, fmt = read_tensor_bits(name, model_file=self.source_model)
        return _bits_to_f64(bits, fmt)

    def _row_lookup(self, name: str):
        if self._rn is not None:
            return self._rn.row_lookup(name, source_model=self.source_model)
        return MmapRowLookup(name, model_file=self.source_model)

    def _load_layer_norms(self, b: int) -> dict:
        norms = {}
        for key in self.ctx.layer_norm_keys:
            if key in ("q_norm", "k_norm"):
                name = f"model.layers.{b}.self_attn.{key}.weight"
            else:
                name = f"model.layers.{b}.{key}.weight"
            try:
                norms[key] = self._raw_f64(name)
            except KeyError:
                pass
        return norms

    def _load_layer_biases(self, b: int) -> dict:
        biases = {}
        for role in getattr(self.ctx, "bias_keys", ()):
            name = f"model.layers.{b}.self_attn.{role}.bias"
            try:
                biases[role] = self._raw_f64(name)
            except KeyError:
                pass
        return biases

    _ALL_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    def _load_layer_linears(self, b: int) -> dict:
        from railnet.artifacts.route_packing import load_route_ids

        compiled = {}
        for name, entry in self.manifest["tensors"].items():
            if entry.get("status") != "PASS" or entry.get("layer") != b:
                continue
            # the route ids are read when first asked for: a tensor whose v3 plan is in the
            # plan cache (railnet/runtime/plan_cache.py) never needs them
            if self._rn is not None:
                ct = self._rn.compiled_tensor(name, lazy=True)
                ct.plan_source = functools.partial(self._rn.plan_source, name)
            else:
                ct = CompiledTensor(
                    str(self.compiled_dir / entry["artifact"]),
                    None,
                    tuple(entry["shape"]),
                    route_ids_loader=functools.partial(load_route_ids, self.compiled_dir, entry),
                )
                ct.plan_source = functools.partial(
                    _route_plan_source, ct.artifact_digest, self.compiled_dir / entry["route_map"]
                )
            compiled[entry["role"]] = ct
        return compiled

    def lm_head_linear(self):
        """The LM head compiled for a card (``compile_model(..., lm_head=True)``), or None."""
        from railnet.artifacts.route_packing import load_route_ids

        for name, entry in self.manifest.get("tensors", {}).items():
            if entry.get("status") != "PASS" or entry.get("role") != "lm_head":
                continue
            if self._rn is not None:
                return self._rn.compiled_tensor(name, lazy=True)
            return CompiledTensor(
                str(self.compiled_dir / entry["artifact"]),
                None,
                tuple(entry["shape"]),
                route_ids_loader=functools.partial(load_route_ids, self.compiled_dir, entry),
            )
        return None

    def preload(self) -> None:
        """Eagerly load and cache all linear layers across the model, and start building
        the LM head's int8 copy (greedy decoding's token, CLM-67) in the background, so the
        first decode steps do not wait for it or take their tokens from the full LM head."""
        for _ in self._linears:
            pass
        if hasattr(self._lm_head, "argmax_rows"):
            from railnet.embedding import start_q8_head

            start_q8_head(self._lm_head)

    @property
    def is_fully_compiled(self) -> bool:
        """True iff every layer has all 7 linear roles compiled (rail path usable)."""
        roles_by_layer: dict[int, set[str]] = {}
        for entry in self.manifest.get("tensors", {}).values():
            if entry.get("status") == "PASS" and "layer" in entry and "role" in entry:
                try:
                    b = int(entry["layer"])
                    roles_by_layer.setdefault(b, set()).add(entry["role"])
                except (ValueError, TypeError):
                    pass
        if roles_by_layer:
            return len(roles_by_layer) == self.n_layers and all(
                all(role in roles_by_layer.get(b, set()) for role in self._ALL_ROLES)
                for b in range(self.n_layers)
            )
        return all(all(role in layer for role in self._ALL_ROLES) for layer in self._linears)

    @classmethod
    def load(
        cls,
        artifact_path: str,
        device=None,
        backend: str = "auto",
        precision: str = "fp64",
        source_model: str | None = None,
        verify: bool = True,
        lazy: bool = True,
    ) -> RailNetModel:
        """Load a compiled directory, its manifest.json, or a ``.rnmodel`` file.

        For a ``.rnmodel`` (format v2), ``verify`` checks every section's
        SHA-256 before use, and ``source_model`` points at the checkpoint when
        the embedding was referenced rather than packed (it is found next to
        the file / in model_data/ otherwise, and checked against the hash the
        file recorded).
        """
        p = Path(artifact_path)
        if p.suffix == ".rnmodel":
            from railnet.artifacts.rnmodel import RnModelFile, is_rnmodel_v2

            if not is_rnmodel_v2(str(p)):
                from railnet.artifacts.reader import read_rnmodel

                return read_rnmodel(str(p), device=device)
            rn = RnModelFile(str(p), verify=verify)
            return cls(
                rn.manifest(source_model),
                p.parent,
                device=device,
                backend=backend,
                precision=precision,
                rnmodel=rn,
                lazy=lazy,
            )
        if p.is_dir():
            manifest_path = p / "manifest.json"
        else:
            manifest_path = p
            p = p.parent
        if not manifest_path.exists():
            raise FileNotFoundError(f"no manifest.json at {manifest_path}")
        return cls(
            json.loads(manifest_path.read_text(encoding="utf-8")),
            p,
            device=device,
            backend=backend,
            precision=precision,
            lazy=lazy,
        )

    @classmethod
    def from_source(cls, safetensors_path, config_path=None, tokenizer_path=None, device=None):
        """A dense-only model built straight from the safetensors — no compile.

        Only ``forward(backend="dense")`` / ``forward_dense`` work; the rail path
        needs a compiled directory (use :meth:`load`). Handy for cross-checking
        the transformer graph against a reference implementation.
        """
        src = Path(safetensors_path).resolve()
        cfg_path = Path(config_path) if config_path else src.parent / "config.json"
        tok_path = Path(tokenizer_path) if tokenizer_path else src.parent / "tokenizer.json"
        config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        manifest = {
            "config": config,
            "source_model": str(src),
            "tokenizer": str(tok_path) if tok_path.exists() else None,
            "num_hidden_layers": config.get("num_hidden_layers"),
            "tensors": {},
            "constants": {
                "final_norm": "model.norm.weight",
                "embedding": "model.embed_tokens.weight",
            },
        }
        return cls(manifest, src.parent, device=device)

    # ---- linear backends -------------------------------------------

    def _rail_backend(self, b: int):
        comp = self._linears[b]

        def lin(short: str, x: np.ndarray) -> np.ndarray:
            if short not in comp:
                raise KeyError(
                    f"layer {b} {short!r} not compiled — run compile_model / railnet compile "
                    "(from_source models are dense-only)"
                )
            c = comp[short]
            if self.device is not None and getattr(self.device, "sim_engine", None) is not None:
                for _ in range(x.shape[0]):
                    self.device.sim_engine.simulate_linear(c, layer_name=f"layer_{b}.{short}")

            if self.device is not None and getattr(self.device, "kind", None) == "pcie":
                driver = getattr(self.device, "pcie_driver", None)
                if driver is None:
                    from .pcie import RailNetPCIeDriver

                    driver = RailNetPCIeDriver(self.device.name)
                    self.device.pcie_driver = driver
                return driver.dispatch_linear(x, c)

            if self.lean and self.backend == "numpy":
                kern = rail_linear
                out = np.empty((x.shape[0], c.out_features), dtype=np.float64)
                for r in range(x.shape[0]):
                    out[r] = kern(x[r].astype(np.float64), c)
                return out

            from railnet.runtime.linear import rail_linear_batch

            # lean: no v3 plans (~5.5 bytes per weight). While build_plans_ahead's thread
            # runs, a linear whose plan is not built yet does not build it here either.
            # Either way the v2 kernel runs instead: the same bits.
            return rail_linear_batch(
                x,
                c,
                backend=self.backend,
                precision=self.precision,
                plan=not self.lean and not self.plans_pending,
            )

        return lin

    # ---- v3 plans built ahead ---------------------------------------

    @property
    def plans_pending(self) -> bool:
        """Whether build_plans_ahead's thread is still building."""
        return self._plan_thread is not None and self._plan_thread.is_alive()

    def build_plans_ahead(self) -> threading.Thread | None:
        """Build every linear's v3 plan in a background thread, layer by layer.

        The exact C++ kernel's rail-major plans (~8 s for Gemma3 1B on 4 vCPUs) are
        otherwise built on first use, inside the first token. Built here, the forward
        runs meanwhile: a linear whose plan is not ready yet runs the v2 kernel, whose
        results are the same bits, and switches to v3 once its plan is there. The
        native calls release the GIL, so the build really overlaps. Returns the thread
        (None when no plan would be used: lean, a card attached, not the exact C++ path).
        A failure is kept in ``plan_error``; the forward then builds plans as before.
        """
        from railnet.runtime.linear import _resolve_backend, v3_plan

        if self._plan_thread is not None:
            return self._plan_thread
        if (
            self.lean
            or self.device is not None
            or self.precision != "fp64"
            or _resolve_backend(self.backend, self.precision) not in ("cpp", "c++", "simd")
        ):
            return None

        def build() -> None:
            try:
                for b in range(self.n_layers):
                    for c in self._linears[b].values():
                        v3_plan(c, build=True)
                    # the layer's route ids went with its plans: give the memory back
                    _trim_heap()
            except BaseException as exc:  # noqa: BLE001 - reported, then the forward builds
                self.plan_error = exc

        self._plan_thread = threading.Thread(target=build, name="railnet-v3-plans", daemon=True)
        self._plan_thread.start()
        return self._plan_thread

    def _dense_weight(self, layer: int, role: str) -> np.ndarray:
        """Reference only — the original weight (BF16 or FP16) streamed from the safetensors.

        Caches the raw uint16 bits (a full 1B model is ~1.25 GB of them); the
        float64 view is rebuilt per call so the reference forward does not
        accumulate ~10 GB of float64 weights.
        """
        name = _weight_name(layer, role)
        cached = self._dense_cache.get(name)
        if cached is None:
            raw, shape, fmt = read_tensor_bits(name, model_file=self.source_model)
            cached = (raw, tuple(shape), fmt)
            if not self.lean:
                self._dense_cache[name] = cached
        raw, shape, fmt = cached
        return _bits_to_f64(raw, fmt).reshape(shape)

    def _dense_backend(self, b: int):
        def lin(short: str, x: np.ndarray) -> np.ndarray:
            return x @ self._dense_weight(b, short).T

        return lin

    def attach_card(
        self, card, act_max: int = 32767, lm_head: bool = False, lm_head_k: int | None = None
    ) -> None:
        """Run linears through a RailNet card's arithmetic (``backend="card"``).

        ``card`` is an INT8 card image path or CardImage (wrapped in a
        CardEmulator), or anything with ``linear(name, x)``: an emulator --
        Bf16wCardEmulator for the BF16-weight card -- or ``CardDevice``, which
        runs every linear on a card through RailNetPCIeDriver. Emulators return
        exactly what the card returns; norms, attention and embedding stay on this
        (host) side.

        ``lm_head``: the greedy token's LM head runs on the card too (a card with
        ``lm_head_topk``): the card's ``lm_head_k`` largest logits (default: as many as
        its top-k unit keeps, ``card.topk``, else 16) and their error bound give the
        host's token (railnet/runtime/card_lm_head.py), the same token; a step they do
        not certify takes the host's LM head as before."""
        from railnet.runtime.card_emulator import CardEmulator

        self._card = card if hasattr(card, "linear") else CardEmulator(card, act_max=act_max)
        self._card_head = None
        if lm_head:
            from railnet.runtime.card_lm_head import CardArgmax

            if not hasattr(self._card, "lm_head_topk"):
                raise ValueError("this card has no top-k unit for the LM head (lm_head_topk)")
            table = getattr(self._lm_head, "_rows", None)
            if table is None:
                raise ValueError("the LM head on the card needs the 16-bit LM head table")
            k = lm_head_k or int(getattr(self._card, "topk", 0) or 16)
            self._card_head = CardArgmax(table, self._lm_head.fmt, k=k)

    def _card_backend(self, b: int):
        card = getattr(self, "_card", None)
        if card is None:
            raise ValueError("backend 'card' needs attach_card(card_image) first")

        def lin(short: str, x: np.ndarray) -> np.ndarray:
            return card.linear(_weight_name(b, short), x)

        return lin

    def _backend(self, name: str):
        if name == "rail":
            return self._rail_backend
        if name == "dense":
            return self._dense_backend
        if name == "card":
            return self._card_backend
        raise ValueError(f"unknown backend {name!r} (expected 'rail', 'dense' or 'card')")

    # ---- execution ------------------------------------------------

    def embed(self, ids) -> np.ndarray:
        """Token rows scaled by context embed_scale."""
        return self._emb.rows_f64([int(t) for t in ids]) * self.ctx.embed_scale

    def run_layers(self, h, caches, pos_offset, backend="rail", capture_hidden=False):
        make_lin = self._backend(backend)
        hidden = []
        for b in range(self.n_layers):
            h, caches[b] = block_forward(
                h,
                self._norms[b],
                make_lin(b),
                self.ctx,
                cache=caches[b],
                pos_offset=pos_offset,
                layer_idx=b,
                biases=self._biases[b],
            )
            if capture_hidden:
                hidden.append(h.copy())
        return (h, caches, hidden) if capture_hidden else (h, caches)

    def run_layers_multi(self, hs, caches, pos_offsets, backend="rail"):
        """``run_layers`` for several sequences at once: sequence i's rows ``hs[i]``, its
        per-layer caches ``caches[i]`` (updated in place) and its first row's position
        ``pos_offsets[i]``. Their rows go through every linear, norm and activation
        together -- one kernel or card call per linear for all of them -- and each one's
        attention over its own cache (``Segments``); each sequence's rows come back as
        ``run_layers`` gives them alone, bit for bit. Returns the list of their rows."""
        if not len(hs) == len(caches) == len(pos_offsets):
            raise ValueError("hs, caches and pos_offsets must have one entry per sequence")
        lengths = [len(h) for h in hs]
        h = np.concatenate(hs) if len(hs) > 1 else hs[0]
        make_lin = self._backend(backend)
        for b in range(self.n_layers):
            seg = Segments(lengths, [c[b] for c in caches], pos_offsets)
            h, seg = block_forward(
                h,
                self._norms[b],
                make_lin(b),
                self.ctx,
                cache=seg,
                layer_idx=b,
                biases=self._biases[b],
            )
            for c, cb in zip(caches, seg.caches):
                c[b] = cb
        return np.split(h, np.cumsum(lengths)[:-1])

    def forward(self, input_ids, backend="rail", capture_hidden=False):
        """Prefill over ``input_ids``; return final-token logits (vocab,) float64.

        With ``capture_hidden=True`` returns ``(logits, [per-layer hidden])``.
        """
        ids = [int(t) for t in np.asarray(input_ids).reshape(-1)]
        if self.device is not None and getattr(self.device, "sim_engine", None) is not None:
            self.device.sim_engine.simulate_pcie_transfer(len(ids), self.ctx.hidden)

        caches: list = [None] * self.n_layers
        out = self.run_layers(
            self.embed(ids), caches, 0, backend=backend, capture_hidden=capture_hidden
        )
        h = out[0]
        logits = self.logits(h)
        return (logits, out[2]) if capture_hidden else logits

    def logits(self, h) -> np.ndarray:
        """Final norm -> tied/untied LM head -> optional logit softcap."""
        from railnet.transformer import softcap

        raw = self._lm_head.logits_chunked(rms_norm(h[-1:], self._final_norm, self.ctx)[0])
        return softcap(raw, self.ctx.final_softcap)

    def logits_rows(self, h) -> np.ndarray:
        """``logits`` of every row of ``h`` (n, hidden) -> (n, vocab): row j equals
        ``logits(h[j : j + 1])`` bit for bit, and the LM head's table is read once."""
        from railnet.transformer import softcap

        hn = np.stack(
            [rms_norm(h[j : j + 1], self._final_norm, self.ctx)[0] for j in range(len(h))]
        )
        rows = getattr(self._lm_head, "logits_rows", None)
        raw = (
            rows(hn)
            if rows is not None
            else np.stack([self._lm_head.logits_chunked(v) for v in hn])
        )
        return softcap(raw, self.ctx.final_softcap)

    def argmax_rows(self, h) -> np.ndarray:
        """The greedy token after every row of ``h``: ``argmax(logits_rows(h), axis=1)``,
        exactly (first index on a tie), from the LM head's int8 copy and its error bound
        (railnet/embedding.py: Q8ArgmaxHead) -- half the table read, the same tokens."""
        rows = getattr(self._lm_head, "argmax_rows", None)
        if rows is None or self.ctx.final_softcap:
            # a softcap may round distinct logits to one value: take the full logits' argmax
            return np.argmax(self.logits_rows(h), axis=1)
        hn = np.stack(
            [rms_norm(h[j : j + 1], self._final_norm, self.ctx)[0] for j in range(len(h))]
        )
        head = getattr(self, "_card_head", None)
        if head is None:
            return np.asarray(rows(hn), dtype=np.int64)
        card: Any = self._card  # attach_card checked it has lm_head_topk
        ids, vals = card.lm_head_topk(self._lm_head.name, hn, head.k)
        toks = [head.token(v, i, z) for v, i, z in zip(hn, ids, vals, strict=True)]
        missing = [j for j, t in enumerate(toks) if t is None]
        if missing:  # not certified: the host's own LM head
            for j, t in zip(missing, rows(hn[missing]), strict=True):
                toks[j] = int(t)
        return np.asarray(toks, dtype=np.int64)

    def next_token(self, h) -> int:
        """The greedy token after ``h``'s last row: ``argmax(logits(h))``, exactly."""
        return int(self.argmax_rows(h[-1:])[0])

    def topk_rows(self, h, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The ``k`` largest logits after every row of ``h``, exactly: ``(ids, logits)``,
        (n, k) each, by logit descending and id ascending on a tie -- sorting
        ``logits_rows(h)`` -- from the LM head's int8 copy and its error bound
        (Q8ArgmaxHead.topk_rows), the candidates computed exactly."""
        from railnet.embedding import topk_exact

        rows = getattr(self._lm_head, "topk_rows", None)
        if rows is None or self.ctx.final_softcap:
            pairs = [topk_exact(row, k) for row in self.logits_rows(h)]
            return np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs])
        hn = np.stack(
            [rms_norm(h[j : j + 1], self._final_norm, self.ctx)[0] for j in range(len(h))]
        )
        ids, vals = rows(hn, k)
        return np.asarray(ids, dtype=np.int64), np.asarray(vals, dtype=np.float64)

    def logprob_rows(self, h, ids=None, top: int = 0):
        """Log probabilities after every row of ``h``: of token ``ids[j]`` after row j (if
        ``ids``), and the ``top`` most likely tokens with theirs -- ``(lps (n,), top_ids
        (n, top), top_lps (n, top))``. From the full logits (``logits_rows``) and the
        host's log softmax (hostmath.log_softmax: the same bits on every machine); the top
        tokens by logit descending, id ascending on a tie, as ``topk_rows``."""
        from railnet import hostmath
        from railnet.embedding import topk_exact

        h = np.atleast_2d(h)
        n = len(h)
        lps = np.full(n, np.nan)
        top_ids = np.zeros((n, top), dtype=np.int64)
        top_lps = np.zeros((n, top))
        for r0 in range(0, n, 16):  # a few rows' full logits at a time
            z = self.logits_rows(h[r0 : r0 + 16])
            lp = hostmath.log_softmax(z)
            for j in range(len(z)):
                if ids is not None:
                    lps[r0 + j] = lp[j, int(ids[r0 + j])]
                if top:
                    t, _ = topk_exact(z[j], top)
                    top_ids[r0 + j] = t
                    top_lps[r0 + j] = lp[j, t]
        return lps, top_ids, top_lps

    def forward_dense(self, input_ids, **kw):
        """Verification reference: same ops, weights streamed dense from the safetensors."""
        return self.forward(input_ids, backend="dense", **kw)

    def generate(
        self, prompt, max_new_tokens: int = 64, tokenizer=None, backend: str = "rail", **sampling
    ) -> dict:
        """``railnet.runtime.generation.generate``: greedy, or sampled with ``temperature``,
        ``top_k``, ``top_p`` and ``seed``."""
        from railnet.runtime.generation import generate

        return generate(
            self,
            prompt,
            max_new_tokens=max_new_tokens,
            tokenizer=tokenizer,
            backend=backend,
            **sampling,
        )

    # ---- tokenizer ----------------------------------------------

    def get_tokenizer(self):
        """The model's tokenizer, loaded once (33 MB of JSON for Gemma3: seconds) and kept;
        ``prefetch_tokenizer`` starts loading it in the background."""
        state = self.__dict__.setdefault("_tokenizer_state", {"lock": threading.Lock()})
        thread = state.get("thread")
        if thread is not None:
            thread.join()
        with state["lock"]:
            if "tokenizer" not in state:
                state["tokenizer"] = self._load_tokenizer()
            return state["tokenizer"]

    def prefetch_tokenizer(self) -> None:
        """Start loading the tokenizer in a background thread (the layers load meanwhile);
        ``get_tokenizer`` waits for it. A failure surfaces there, as without the prefetch."""
        state = self.__dict__.setdefault("_tokenizer_state", {"lock": threading.Lock()})
        if "tokenizer" in state or state.get("thread") is not None:
            return

        def load():
            with state["lock"]:
                if "tokenizer" not in state:
                    try:
                        state["tokenizer"] = self._load_tokenizer()
                    except Exception:  # get_tokenizer loads again and raises it
                        pass

        state["thread"] = threading.Thread(target=load, name="tokenizer", daemon=True)
        state["thread"].start()

    def _load_tokenizer(self):
        embedded = self._rn.tokenizer_json() if self._rn is not None else None
        if embedded is not None:
            try:
                from tokenizers import Tokenizer
            except ImportError as e:
                raise ImportError(
                    "pip install tokenizers  (or: pip install 'railnet[gemma]')"
                ) from e
            return Tokenizer.from_str(embedded)
        if self.tokenizer_path is None or not Path(self.tokenizer_path).exists():
            raise FileNotFoundError(
                "no tokenizer.json recorded in the manifest — pass tokenizer= to generate()"
            )
        try:
            from tokenizers import Tokenizer
        except ImportError as e:
            raise ImportError("pip install tokenizers  (or: pip install 'railnet[gemma]')") from e
        return Tokenizer.from_file(str(self.tokenizer_path))
