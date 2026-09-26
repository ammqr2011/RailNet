"""Benchmark model loading times and memory across formats:
1. .rnmodel (verified: checksumming all sections)
2. .rnmodel (lazy mmap: verify=False)
3. compiled/ directory format (manifest + per-tensor files)
4. model.safetensors (dense reference from safetensors)

Runs each format in an isolated subprocess to ensure clean memory and GC state.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def get_process_memory_mb() -> float:
    """Return process WorkingSetSize in MB on Windows, or 0.0 on fallback."""
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def _worker_run(mode: str, path: str, extra: str | None = None) -> None:
    """Worker function executed inside an isolated subprocess."""
    from railnet.runtime.transformer import RailNetModel  # imports are not load time

    mem_before = get_process_memory_mb()
    t0 = time.perf_counter()
    first_token = mode.endswith("_first_token")
    if first_token:
        mode = mode[: -len("_first_token")]

    if mode == "rnmodel_lazy":
        model = RailNetModel.load(path, verify=False, lazy=True)
    elif mode == "rnmodel_eager":
        model = RailNetModel.load(path, verify=False, lazy=False)
    elif mode == "rnmodel_verified":
        model = RailNetModel.load(path, verify=True, lazy=True)
    elif mode == "compiled_dir_lazy":
        model = RailNetModel.load(path, lazy=True)
    elif mode == "compiled_dir_eager":
        model = RailNetModel.load(path, lazy=False)
    elif mode == "safetensors_dense":
        config_path = str(Path(extra) / "config.json") if extra else None
        tok_path = str(Path(extra) / "tokenizer.json") if extra else None
        model = RailNetModel.from_source(path, config_path=config_path, tokenizer_path=tok_path)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    load_time_sec = time.perf_counter() - t0
    extra_fields = {}
    if first_token:
        # time to the first token's logits: a lazy model loads every layer on the way
        t1 = time.perf_counter()
        model.forward([2])
        extra_fields["first_forward_sec"] = round(time.perf_counter() - t1, 3)
        extra_fields["time_to_first_logits_sec"] = round(time.perf_counter() - t0, 3)
        mode += "_first_token"
    mem_after = get_process_memory_mb()

    result = {
        "mode": mode,
        "load_time_ms": round(load_time_sec * 1000.0, 2),
        "load_time_sec": round(load_time_sec, 4),
        "rss_before_mb": round(mem_before, 2),
        "rss_after_mb": round(mem_after, 2),
        "rss_delta_mb": round(max(0.0, mem_after - mem_before), 2),
        "fully_compiled": getattr(model, "is_fully_compiled", False),
        "layers": getattr(model, "n_layers", 0),
        **extra_fields,
    }
    print("__RESULT__" + json.dumps(result))


def measure_in_subprocess(mode: str, path: str, extra: str | None = None) -> dict:
    cmd = [
        sys.executable,
        "-u",
        __file__,
        "--worker",
        "--mode",
        mode,
        "--path",
        path,
    ]
    if extra:
        cmd.extend(["--extra", extra])

    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("__RESULT__"):
            return json.loads(line[len("__RESULT__") :])
    raise RuntimeError(
        f"Worker did not return result. Output:\n{proc.stdout}\nError:\n{proc.stderr}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark model loading times across formats")
    parser.add_argument("--worker", action="store_true", help="Internal worker mode")
    parser.add_argument("--mode", type=str, help="Benchmark mode for worker")
    parser.add_argument("--path", type=str, help="Target file or directory path")
    parser.add_argument("--extra", type=str, default=None, help="Extra path argument")
    parser.add_argument(
        "--out", type=str, default=str(ROOT / "results/model_loading_benchmark.json")
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="isolated runs per mode; the median is reported, every run is kept",
    )
    args = parser.parse_args()

    if args.worker:
        _worker_run(args.mode, args.path, args.extra)
        return 0

    print("=" * 80)
    print("  RailNet Model Loading Benchmark (Isolated Subprocesses)")
    print("=" * 80)

    rnmodel_path = next(
        (p for p in (ROOT / "compiled_v2.rnmodel", ROOT / "compiled.rnmodel") if p.exists()), None
    )
    compiled_dir = ROOT / "compiled"
    safetensors_path = ROOT / "model_data/model.safetensors"
    model_data_dir = ROOT / "model_data"

    runs = []
    if rnmodel_path is not None:
        runs += [
            ("rnmodel_lazy", rnmodel_path, None, ".rnmodel open (verify=False, lazy)"),
            (
                "rnmodel_verified",
                rnmodel_path,
                None,
                ".rnmodel open, every section and the referenced embedding hashed (verify=True)",
            ),
            (
                "rnmodel_eager",
                rnmodel_path,
                None,
                ".rnmodel, every layer's route ids unpacked (verify=False)",
            ),
            (
                "rnmodel_lazy_first_token",
                rnmodel_path,
                None,
                ".rnmodel open, then the first token's logits",
            ),
        ]
    if compiled_dir.exists():
        runs += [("compiled_dir_lazy", compiled_dir, None, "compiled/ directory (lazy)")]
    if safetensors_path.exists():
        runs += [
            ("safetensors_dense", safetensors_path, model_data_dir, "dense safetensors reference")
        ]

    import statistics

    benchmarks = []
    for i, (mode, path, extra, label) in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {label} ...", flush=True)
        reps = [
            measure_in_subprocess(mode, str(path), str(extra) if extra else None)
            for _ in range(max(1, args.repeat))
        ]
        res = dict(reps[len(reps) // 2])
        for key in (
            "load_time_sec",
            "time_to_first_logits_sec",
            "first_forward_sec",
            "rss_delta_mb",
        ):
            if key in res:
                vals = [r[key] for r in reps]
                res[key] = round(statistics.median(vals), 4)
                if len(vals) > 1:
                    res[key + "_runs"] = vals
        res["load_time_ms"] = round(res["load_time_sec"] * 1000.0, 2)
        res["repeats"] = len(reps)
        res["path"] = Path(path).name
        res["description"] = label
        line = f"      -> {res['load_time_sec']} s | RAM +{res['rss_delta_mb']} MB"
        if "time_to_first_logits_sec" in res:
            line += f" | first logits after {res['time_to_first_logits_sec']} s"
        print(line, flush=True)
        benchmarks.append(res)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": (
            "wall-clock seconds on a shared desktop (other applications running); medians of "
            "--repeat isolated subprocesses, every run kept"
        ),
        "benchmarks": benchmarks,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved benchmark results to:", out_path)
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
