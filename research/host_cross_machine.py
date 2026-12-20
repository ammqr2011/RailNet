"""The host's bits on CPUs of other kinds: numpy's own math against railnet/hostmath.py.

A CPU of another kind is emulated on this one: NPY_DISABLE_CPU_FEATURES turns off numpy's
SIMD code for AVX-512 (as on most desktop CPUs) or for AVX2 too (an older CPU), and
OPENBLAS_CORETYPE picks OpenBLAS's kernel for another CPU (Haswell -- also what AMD Zen
gets --, Sandy Bridge). For each profile:

* numpy's exp, tanh, power, sin, cos and the attention's two matrix products (one decode
  step's shapes and a 256-token prefill's) on fixed inputs: the share of values whose bits
  differ from this machine's default (sin and cos are glibc's here on every profile -- the
  difference they make is between C libraries, Linux's and Windows', not emulated);
* the host's (hostmath) versions of the same: the same bits or not;
* Gemma3 1B on the exact CPU path: a 300-token prefill and two decode steps, the hidden
  states hashed (as research/host_blas_threads.py hashes them), and 24 sampled tokens
  (temperature 0.8, top-k 40, top-p 0.95, seed 1234; railnet/runtime/sampling.py).

    python research/host_cross_machine.py -> results/host_cross_machine.json

MEASURED on CPU (this container; the other CPUs emulated as above).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

_AVX512 = "X86_V4 AVX512_ICL AVX512_SPR AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL"
_AVX2 = "X86_V3 AVX2 FMA3 AVX F16C"
PROFILES = {
    "this machine (AVX-512, OpenBLAS SkylakeX)": {},
    "no AVX-512 (numpy AVX2, OpenBLAS Haswell -- also AMD Zen's)": {
        "NPY_DISABLE_CPU_FEATURES": _AVX512,
        "OPENBLAS_CORETYPE": "Haswell",
    },
    "no AVX2 (numpy SSE, OpenBLAS SandyBridge)": {
        "NPY_DISABLE_CPU_FEATURES": f"{_AVX512} {_AVX2}",
        "OPENBLAS_CORETYPE": "Sandybridge",
    },
}

_PRIMITIVES = r"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from railnet import hostmath as hm
rng = np.random.default_rng(0)
x = rng.standard_normal(200_000) * 4
half = np.arange(0, 256, 2, dtype=np.float64)
# the rotary angles, from frequencies that are the same everywhere (numpy's power is not)
emb = np.arange(300, 556, dtype=np.float64)[:, None] * hm.power(1e6, -(half / 256))[None, :]
q1, k1 = rng.standard_normal((1, 4, 256)), rng.standard_normal((1, 1024, 256))
p1 = rng.random((1, 4, 1024))
qp, kp = rng.standard_normal((1, 1024, 256)), rng.standard_normal((1, 256, 256))
pp = rng.random((1, 1024, 256))
numpy_out = {
    "exp": np.exp(-np.abs(x)),
    "tanh": np.tanh(x),
    "power": np.power(1e6, -(np.arange(0, 256, 2.0) / 256)),
    "sin": np.sin(emb),
    "cos": np.cos(emb),
    "scores_decode": q1 @ k1.transpose(0, 2, 1),
    "mix_decode": p1 @ k1,
    "scores_prefill": qp @ kp.transpose(0, 2, 1),
    "mix_prefill": pp @ kp,
}
s, c = hm.sincos(emb)
host_out = {
    "exp": hm.exp(-np.abs(x)),
    "tanh": hm.tanh(x),
    "power": hm.power(1e6, -(np.arange(0, 256, 2.0) / 256)),
    "sin": s,
    "cos": c,
    "scores_decode": hm.attn_scores(q1, k1),
    "mix_decode": hm.attn_mix(p1, k1),
    "scores_prefill": hm.attn_scores(qp, kp),
    "mix_prefill": hm.attn_mix(pp, kp),
}
np.savez(sys.argv[2], **{f"numpy_{k}": v for k, v in numpy_out.items()},
         **{f"host_{k}": v for k, v in host_out.items()})
"""

_GEMMA = r"""
import hashlib, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from railnet.runtime.transformer import RailNetModel
model = RailNetModel.load("compiled", source_model="model_data/model.safetensors")
caches = [None] * model.n_layers
h, _ = model.run_layers(model.embed(list(range(1000, 1300))), caches, 0, backend="rail")
hs = [h]
for i, pos in enumerate((300, 301)):
    h, _ = model.run_layers(model.embed([1234 + i]), caches, pos, backend="rail")
    hs.append(h)
np.save(sys.argv[2], np.concatenate([np.ravel(x) for x in hs]))
digest = hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in hs))
sampled = model.generate(
    "Write a short poem about the sea.", max_new_tokens=24, temperature=0.8, top_k=40,
    top_p=0.95, seed=1234,
)["tokens"]
print(json.dumps({"sha256": digest.hexdigest()[:16], "sampled": sampled}))
"""

# The same probe at 9a4a537 (2026-10-06), before the host used railnet/hostmath.py: numpy's
# own exp, tanh, power, sin, cos and OpenBLAS's products (RAILNET_BLAS_THREADS=1).
BEFORE = {
    "this machine (AVX-512, OpenBLAS SkylakeX)": "dd773204c8f2856f",
    "no AVX-512 (numpy AVX2, OpenBLAS Haswell -- also AMD Zen's)": "feb09a26e6e7de46",
    "no AVX2 (numpy SSE, OpenBLAS SandyBridge)": "c6abb32edd229036",
}
BEFORE_DIFFERING = {  # share of hidden-state values whose bits differ from this machine's
    "no AVX-512 (numpy AVX2, OpenBLAS Haswell -- also AMD Zen's)": 0.9804,
    "no AVX2 (numpy SSE, OpenBLAS SandyBridge)": 0.9882,
}


def _run(code: str, env_extra: dict, out: Path) -> str:
    env = dict(os.environ, RAILNET_BLAS_THREADS="1", **env_extra)
    res = subprocess.run(
        [sys.executable, "-c", code, str(ROOT), str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode:
        raise RuntimeError(res.stderr[-3000:])
    return res.stdout


def _differ(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a.view(np.int64) != b.view(np.int64)))


def main() -> int:
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="railnet_xm_"))
    rows = {}
    base = None
    for i, (name, extra) in enumerate(PROFILES.items()):
        t0 = time.perf_counter()
        prim = tmp / f"prim{i}.npz"
        _run(_PRIMITIVES, extra, prim)
        got = dict(np.load(prim))
        gemma = tmp / f"gemma{i}.npy"
        probe = json.loads(_run(_GEMMA, extra, gemma).strip().splitlines()[-1])
        sha = probe["sha256"]
        hidden = np.load(gemma)
        if base is None:
            base = (got, hidden)
        row = {
            "env": extra,
            "numpy_share_of_values_differing": {
                k[6:]: round(_differ(got[k], base[0][k]), 4) for k in got if k.startswith("numpy_")
            },
            "host_share_of_values_differing": {
                k[5:]: round(_differ(got[k], base[0][k]), 4) for k in got if k.startswith("host_")
            },
            "gemma3_hidden_sha256": sha,
            "gemma3_hidden_share_differing": round(_differ(hidden, base[1]), 4),
            "gemma3_hidden_sha256_before": BEFORE[name],
            "gemma3_sampled_tokens": probe["sampled"],
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        if name in BEFORE_DIFFERING:
            row["gemma3_hidden_share_differing_before"] = BEFORE_DIFFERING[name]
        rows[name] = row
        print(name, json.dumps(row), flush=True)
    shas = {r["gemma3_hidden_sha256"] for r in rows.values()}
    sampled = {tuple(r["gemma3_sampled_tokens"]) for r in rows.values()}
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": "other CPUs emulated with NPY_DISABLE_CPU_FEATURES and OPENBLAS_CORETYPE; "
        "Gemma3 1B: the hidden states of a 300-token prefill and two decode steps on the "
        "exact CPU path, one BLAS thread, and 24 tokens sampled with seed 1234; *_before: "
        "the same probe at 9a4a537",
        "profiles": rows,
        "gemma3_same_bits_on_every_profile": len(shas) == 1,
        "gemma3_same_bits_on_every_profile_before": len(set(BEFORE.values())) == 1,
        "gemma3_same_sampled_tokens_on_every_profile": len(sampled) == 1,
        "evidence_tier": "MEASURED on CPU (this container; other CPUs emulated)",
    }
    out = ROOT / "results" / "host_cross_machine.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0 if len(shas) == 1 and len(sampled) == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
