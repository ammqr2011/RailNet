"""How long does loading a compiled model take, and from which format?

    python research/measure_load_time.py --compiled compiled --rnmodel compiled.rnmodel

Model load is a one-time cost, but it was never measured: the compiled
directory parses 182 JSON artifacts (~90 MB of indent=2 text) and fills each
tensor's term tables with a Python loop over a dict, then unpacks every
bit-packed route map. The .rnmodel container stores the same routing tables as
binary arrays and fills the term tables with one vectorized scatter, so this
script measures what that is worth end to end.

Reported per format: wall time and resident-memory growth for
RailNetModel.load(), plus a breakdown of where the directory spends its time
(JSON parse vs route-map unpack vs term-table build). Writes
results/load_time.json.

The two loads are run in separate processes (`--phase`) so one cannot warm
caches or hold memory for the other; the parent just collects their JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _rss_gb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float("nan")


def _phase_directory(compiled: str, verify_sections: bool) -> dict:
    from railnet.runtime.transformer import RailNetModel

    before = _rss_gb()
    t0 = time.perf_counter()
    model = RailNetModel.load(compiled, backend="numpy")
    elapsed = time.perf_counter() - t0
    tensors = sum(len(layer) for layer in model._linears)
    return {
        "seconds": round(elapsed, 2),
        "rss_growth_gb": round(_rss_gb() - before, 2),
        "tensors_loaded": tensors,
    }


def _phase_rnmodel(path: str, verify_sections: bool) -> dict:
    from railnet.runtime.transformer import RailNetModel

    before = _rss_gb()
    t0 = time.perf_counter()
    model = RailNetModel.load(path, backend="numpy", verify=verify_sections)
    elapsed = time.perf_counter() - t0
    tensors = sum(len(layer) for layer in model._linears)
    return {
        "seconds": round(elapsed, 2),
        "rss_growth_gb": round(_rss_gb() - before, 2),
        "tensors_loaded": tensors,
        "sections_verified": verify_sections,
    }


def _phase_breakdown(compiled: str) -> dict:
    """Where the directory format's time goes, on one representative tensor."""
    import json as _json

    from railnet.artifacts.manifest import verify_checksum
    from railnet.artifacts.route_packing import load_route_ids
    from railnet.kernel import CompiledTensor

    cdir = Path(compiled)
    _ok, manifest = verify_checksum(str(cdir / "manifest.json"))
    name = "model.layers.0.mlp.down_proj.weight"
    entry = manifest["tensors"][name]

    t0 = time.perf_counter()
    data = _json.loads((cdir / entry["artifact"]).read_text())
    t_json = time.perf_counter() - t0

    t0 = time.perf_counter()
    ids = load_route_ids(cdir, entry)
    t_unpack = time.perf_counter() - t0

    t0 = time.perf_counter()
    CompiledTensor(str(cdir / entry["artifact"]), ids, tuple(entry["shape"]))
    t_build = time.perf_counter() - t0

    return {
        "tensor": name,
        "routes": len(data["routes"]),
        "json_parse_s": round(t_json, 3),
        "route_unpack_s": round(t_unpack, 3),
        "compiled_tensor_total_s": round(t_build, 3),
        "note": "compiled_tensor_total_s re-reads and re-parses the JSON, so it "
        "includes json_parse_s; the remainder is the term-table build.",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiled", default=str(ROOT / "compiled"))
    ap.add_argument("--rnmodel", default=str(ROOT / "compiled.rnmodel"))
    ap.add_argument("--out", default=str(ROOT / "results/load_time.json"))
    ap.add_argument("--phase", default=None, help="internal: run one phase and print JSON")
    args = ap.parse_args()

    if args.phase == "directory":
        print(json.dumps(_phase_directory(args.compiled, False)))
        return 0
    if args.phase == "rnmodel":
        print(json.dumps(_phase_rnmodel(args.rnmodel, True)))
        return 0
    if args.phase == "rnmodel-noverify":
        print(json.dumps(_phase_rnmodel(args.rnmodel, False)))
        return 0
    if args.phase == "breakdown":
        print(json.dumps(_phase_breakdown(args.compiled)))
        return 0

    report: dict = {"compiled": args.compiled, "rnmodel": args.rnmodel}
    for phase in ("directory", "rnmodel", "rnmodel-noverify", "breakdown"):
        print(f"[{phase}] ...", flush=True)
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        out = subprocess.run(
            [
                sys.executable,
                __file__,
                "--phase",
                phase,
                "--compiled",
                args.compiled,
                "--rnmodel",
                args.rnmodel,
            ],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(ROOT),
        )
        if out.returncode != 0:
            report[phase] = {"error": out.stderr.strip()[-800:]}
            print(f"      FAILED: {out.stderr.strip()[-300:]}", flush=True)
            continue
        report[phase] = json.loads(out.stdout.strip().splitlines()[-1])
        print(f"      {report[phase]}", flush=True)

    d, r = report.get("directory", {}), report.get("rnmodel", {})
    if d.get("seconds") and r.get("seconds"):
        report["speedup_rnmodel_vs_directory"] = round(d["seconds"] / r["seconds"], 2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n-> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
