"""RailNet C++ SIMD native extension auto-builder and ctypes loader."""

import ctypes
import os
import platform
import subprocess
from pathlib import Path
from typing import Optional

CSRC_DIR = Path(__file__).parent.resolve()
CPP_SRC = CSRC_DIR / "rail_kernel.cpp"
H_SRC = CSRC_DIR / "rail_kernel.h"


def get_lib_filename() -> str:
    system = platform.system()
    if system == "Windows":
        return "rail_kernel.dll"
    elif system == "Darwin":
        return "librailnet_kernel.dylib"
    else:
        return "librailnet_kernel.so"


def get_lib_path() -> Path:
    return CSRC_DIR / get_lib_filename()


def _find_vswhere() -> Optional[str]:
    vswhere_candidates = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe",
        r"C:\Program Files\Microsoft Visual Studio\Installer\vswhere.exe",
    ]
    for p in vswhere_candidates:
        if os.path.exists(p):
            return p
    return None


def _find_msvc_cl() -> Optional[str]:
    vswhere = _find_vswhere()
    if not vswhere:
        return None
    try:
        cmd = [
            vswhere,
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        if not out:
            return None
        vc_tools_dir = Path(out) / "VC" / "Tools" / "MSVC"
        if not vc_tools_dir.exists():
            return None
        versions = sorted(vc_tools_dir.iterdir(), reverse=True)
        for v in versions:
            cl = v / "bin" / "Hostx64" / "x64" / "cl.exe"
            if cl.exists():
                return str(cl)
    except Exception:
        pass
    return None


def compile_with_gcc_clang(compiler: str, out_path: Path) -> bool:
    cmd = [
        compiler,
        "-O3",
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-mavx2",
        "-mfma",
        # GCC fuses a*b + c into an FMA by default (-ffp-contract=fast), which
        # changes rounding and would break bit-identity of the exact fp64
        # kernel with the numpy reference. The fp32 path's explicit FMA
        # intrinsics are unaffected.
        "-ffp-contract=off",
        "-fopenmp",
        str(CPP_SRC),
        "-o",
        str(out_path),
    ]
    env = os.environ.copy()
    c_parent = str(Path(compiler).parent)
    if c_parent and c_parent not in env.get("PATH", ""):
        env["PATH"] = f"{c_parent};{env.get('PATH', '')}"

    try:
        res = subprocess.run(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        return res.returncode == 0 and out_path.exists()
    except Exception:
        return False


def compile_with_msvc(cl_path: str, out_path: Path) -> bool:
    cmd = [
        cl_path,
        "/O2",
        "/LD",
        "/EHsc",
        "/std:c++17",
        "/arch:AVX2",
        "/fp:precise",  # no reassociation, no contraction (exact fp64 kernel)
        "/openmp",
        "/DRAILNET_EXPORTS",
        str(CPP_SRC),
        f"/Fe:{out_path}",
    ]
    try:
        res = subprocess.run(
            cmd, cwd=str(CSRC_DIR), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        return res.returncode == 0 and out_path.exists()
    except Exception:
        return False


EXPECTED_EXACT_ORDER_VERSION = 1


def _source_hash() -> str:
    import hashlib

    h = hashlib.sha256()
    for path in (CPP_SRC, H_SRC, Path(__file__)):
        h.update(path.read_bytes())
    return h.hexdigest()


def _stamp_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.name + ".srchash")


def build_native_kernel(force: bool = False) -> Optional[Path]:
    """Compile rail_kernel.cpp to a shared library if it is missing or stale.

    Stale = built from a different rail_kernel.cpp / .h / build recipe than the
    one on disk (a SHA-256 stamp is kept next to the library). Previously an
    existing library was always reused, so an edited kernel silently kept
    running the old code.
    """
    out_path = get_lib_path()
    stamp = _stamp_path(out_path)
    fresh = out_path.exists() and stamp.exists() and stamp.read_text().strip() == _source_hash()
    if fresh and not force:
        return out_path
    built = _build(out_path)
    if built is not None:
        stamp.write_text(_source_hash())
        return built
    # Could not rebuild: an old library may still exist. Return it -- callers
    # check railnet_exact_order_version before trusting it as exact.
    return out_path if out_path.exists() else None


def _build(out_path: Path) -> Optional[Path]:
    # A loaded DLL cannot be overwritten on Windows; build beside it and swap.
    tmp_path = out_path.with_name(out_path.stem + ".build" + out_path.suffix)
    if tmp_path.exists():
        tmp_path.unlink()
    result = _build_to(tmp_path)
    if result is None:
        return None
    try:
        tmp_path.replace(out_path)
    except OSError:
        return None
    return out_path


def _build_to(out_path: Path) -> Optional[Path]:
    candidates = ["g++", "clang++", "c++"]
    w64_gpp = Path(__file__).resolve().parents[2] / "w64devkit" / "bin" / "g++.exe"
    if w64_gpp.exists():
        candidates.insert(0, str(w64_gpp))

    # Try GCC / Clang first if available
    for cc in candidates:
        try:
            env = os.environ.copy()
            c_parent = str(Path(cc).parent)
            if c_parent and c_parent not in env.get("PATH", ""):
                env["PATH"] = f"{c_parent};{env.get('PATH', '')}"
            if (
                subprocess.run(
                    [cc, "--version"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                ).returncode
                == 0
            ):
                if compile_with_gcc_clang(cc, out_path):
                    return out_path
        except Exception:
            pass

    # Try MSVC on Windows
    if platform.system() == "Windows":
        cl = _find_msvc_cl()
        if cl and compile_with_msvc(cl, out_path):
            return out_path

    return None


_LOADED_LIB = None


def exact_order_version(dll) -> int:
    """The exact-order version a loaded library implements (0 = none / old build)."""
    fn = getattr(dll, "railnet_exact_order_version", None)
    if fn is None:
        return 0
    fn.argtypes = []
    fn.restype = ctypes.c_int
    return int(fn())


# How long an idle OpenMP thread spins before it sleeps (libgomp's GOMP_SPINCOUNT).
# libgomp's default (300,000) keeps idle threads busy between the ~180 kernel calls of
# a decode step; on a machine where anything else keeps one core busy they then crowd
# out the threads doing the work, and an exact Gemma3 1B decode token went from ~0.38 s
# to ~1.3-1.5 s (4 vCPUs, one `yes` process). At 1,000 it took ~0.55 s under that load
# and the same ~0.38 s idle. Set only when the user has set neither variable, and only
# effective if libgomp is not loaded yet (it reads the environment once).
OPENMP_SPINCOUNT = "1000"
_SPIN_ENV = ("GOMP_SPINCOUNT", "OMP_WAIT_POLICY")


def _bound_openmp_spinning(environ=os.environ) -> bool:
    """Set GOMP_SPINCOUNT before the library (and with it libgomp) loads, unless the
    user chose a wait policy. Returns whether it set it."""
    if any(k in environ for k in _SPIN_ENV):
        return False
    environ["GOMP_SPINCOUNT"] = OPENMP_SPINCOUNT
    return True


def get_native_kernel(force_rebuild: bool = False):
    """Loads and returns the ctypes CDLL handle to the compiled kernel."""
    global _LOADED_LIB
    if _LOADED_LIB is not None and not force_rebuild:
        return _LOADED_LIB
    _bound_openmp_spinning()

    lib_path = build_native_kernel(force=force_rebuild)
    if lib_path is None or not lib_path.exists():
        return None

    try:
        w64_bin = Path(__file__).resolve().parents[2] / "w64devkit" / "bin"
        if w64_bin.exists():
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(w64_bin))
                except Exception:
                    pass
            os.environ["PATH"] = f"{str(w64_bin)};{os.environ.get('PATH', '')}"

        dll = ctypes.CDLL(str(lib_path))

        # Setup signatures
        dll.railnet_has_avx2.argtypes = []
        dll.railnet_has_avx2.restype = ctypes.c_int

        dll.railnet_has_avx512.argtypes = []
        dll.railnet_has_avx512.restype = ctypes.c_int
        if hasattr(dll, "railnet_v3_avx512"):
            dll.railnet_v3_avx512.argtypes = [ctypes.c_int]
            dll.railnet_v3_avx512.restype = ctypes.c_int
        if hasattr(dll, "railnet_v3_table_budget"):
            dll.railnet_v3_table_budget.argtypes = [ctypes.c_int64]
            dll.railnet_v3_table_budget.restype = ctypes.c_int64

        dll.railnet_get_num_threads.argtypes = []
        dll.railnet_get_num_threads.restype = ctypes.c_int

        dll.railnet_set_num_threads.argtypes = [ctypes.c_int]
        dll.railnet_set_num_threads.restype = None

        # railnet_linear_fp32
        dll.railnet_linear_fp32.argtypes = [
            ctypes.c_void_p,  # const float* x
            ctypes.c_void_p,  # const int32_t* route_ids
            ctypes.c_void_p,  # const int32_t* term_rail
            ctypes.c_void_p,  # const int8_t* term_sign
            ctypes.c_void_p,  # const float* rails
            ctypes.c_void_p,  # float* y
            ctypes.c_int64,  # out_features
            ctypes.c_int64,  # in_features
            ctypes.c_int32,  # rail_count
            ctypes.c_int32,  # max_terms
            ctypes.c_int32,  # num_threads
        ]
        dll.railnet_linear_fp32.restype = ctypes.c_int

        # railnet_linear_fp64
        dll.railnet_linear_fp64.argtypes = [
            ctypes.c_void_p,  # const double* x
            ctypes.c_void_p,  # const int32_t* route_ids
            ctypes.c_void_p,  # const int32_t* term_rail
            ctypes.c_void_p,  # const int8_t* term_sign
            ctypes.c_void_p,  # const double* rails
            ctypes.c_void_p,  # double* y
            ctypes.c_int64,  # out_features
            ctypes.c_int64,  # in_features
            ctypes.c_int32,  # rail_count
            ctypes.c_int32,  # max_terms
            ctypes.c_int32,  # num_threads
        ]
        dll.railnet_linear_fp64.restype = ctypes.c_int

        # railnet_linear_fp64_batch (absent from libraries built before it)
        if hasattr(dll, "railnet_linear_fp64_batch"):
            dll.railnet_linear_fp64_batch.argtypes = [
                ctypes.c_void_p,  # const double* x [n_tokens, in]
                ctypes.c_void_p,  # const int32_t* route_ids
                ctypes.c_void_p,  # const int32_t* term_rail
                ctypes.c_void_p,  # const int8_t* term_sign
                ctypes.c_void_p,  # const double* rails
                ctypes.c_void_p,  # double* y [n_tokens, out]
                ctypes.c_int64,  # n_tokens
                ctypes.c_int64,  # out_features
                ctypes.c_int64,  # in_features
                ctypes.c_int32,  # rail_count
                ctypes.c_int32,  # max_terms
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_linear_fp64_batch.restype = ctypes.c_int

        # branch-free exact fp64 kernels (absent from libraries built before them)
        v2_args: list[type] = [
            ctypes.c_void_p,  # const double* x
            ctypes.c_void_p,  # const void* route_ids
            ctypes.c_int32,  # route_bytes (2 or 4)
            ctypes.c_void_p,  # const int32_t* term_rail
            ctypes.c_void_p,  # const int8_t* term_sign
            ctypes.c_int64,  # n_routes
            ctypes.c_void_p,  # const double* rails
            ctypes.c_void_p,  # double* y
        ]
        if hasattr(dll, "railnet_linear_fp64_v2"):
            dll.railnet_linear_fp64_v2.argtypes = v2_args + [
                ctypes.c_int64,  # out_features
                ctypes.c_int64,  # in_features
                ctypes.c_int32,  # rail_count
                ctypes.c_int32,  # max_terms
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_linear_fp64_v2.restype = ctypes.c_int
        if hasattr(dll, "railnet_linear_fp64_batch_v2"):
            dll.railnet_linear_fp64_batch_v2.argtypes = v2_args + [
                ctypes.c_int64,  # n_tokens
                ctypes.c_int64,  # out_features
                ctypes.c_int64,  # in_features
                ctypes.c_int32,  # rail_count
                ctypes.c_int32,  # max_terms
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_linear_fp64_batch_v2.restype = ctypes.c_int

        # rail-major exact fp64 kernels (absent from libraries built before them)
        if hasattr(dll, "railnet_fp64_v3_plan"):
            dll.railnet_fp64_v3_plan.argtypes = [
                ctypes.c_void_p,  # const void* route_ids
                ctypes.c_int32,  # route_bytes (2 or 4)
                ctypes.c_void_p,  # const int32_t* term_rail
                ctypes.c_void_p,  # const int8_t* term_sign
                ctypes.c_int64,  # n_routes
                ctypes.c_int64,  # out_features
                ctypes.c_int64,  # in_features
                ctypes.c_int32,  # rail_count
                ctypes.c_int32,  # max_terms
                ctypes.c_void_p,  # int64_t* row_offsets [out_features + 1]
                ctypes.c_void_p,  # uint16_t* plan (NULL: size only)
                ctypes.c_int64,  # plan_words
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_fp64_v3_plan.restype = ctypes.c_int64
        v3_args: list[type] = [
            ctypes.c_void_p,  # const double* x
            ctypes.c_void_p,  # const uint16_t* plan
            ctypes.c_void_p,  # const int64_t* row_offsets
            ctypes.c_void_p,  # const double* rails
            ctypes.c_void_p,  # double* y
        ]
        if hasattr(dll, "railnet_linear_fp64_v3"):
            dll.railnet_linear_fp64_v3.argtypes = v3_args + [
                ctypes.c_int64,  # out_features
                ctypes.c_int64,  # in_features
                ctypes.c_int32,  # rail_count
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_linear_fp64_v3.restype = ctypes.c_int
        if hasattr(dll, "railnet_linear_fp64_batch_v3"):
            dll.railnet_linear_fp64_batch_v3.argtypes = v3_args + [
                ctypes.c_int64,  # n_tokens
                ctypes.c_int64,  # out_features
                ctypes.c_int64,  # in_features
                ctypes.c_int32,  # rail_count
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_linear_fp64_batch_v3.restype = ctypes.c_int

        # the rail-basis learner's greedy routing (absent from older libraries)
        if hasattr(dll, "railnet_greedy_routes"):
            dll.railnet_greedy_routes.argtypes = [
                ctypes.c_void_p,  # const double* targets
                ctypes.c_int64,  # n
                ctypes.c_void_p,  # const double* rail_values
                ctypes.c_int32,  # rail_count
                ctypes.c_int32,  # max_terms
                ctypes.c_void_p,  # int16_t* routes [n, max_terms]
                ctypes.c_void_p,  # int8_t* signs [n, max_terms]
                ctypes.c_void_p,  # double* residual [n]
                ctypes.c_void_p,  # int8_t* active_terms [n]
            ]
            dll.railnet_greedy_routes.restype = ctypes.c_int

        if hasattr(dll, "railnet_exhaustive_routes"):
            dll.railnet_exhaustive_routes.argtypes = [
                ctypes.c_int32,  # codec: 0 bf16, 1 fp16
                ctypes.c_void_p,  # const uint16_t* target_bits
                ctypes.c_void_p,  # const uint8_t* routed
                ctypes.c_int64,  # n_targets
                ctypes.c_void_p,  # const uint16_t* rail_bits
                ctypes.c_int32,  # rail_count
                ctypes.c_int32,  # max_terms
                ctypes.c_void_p,  # int8_t* stage
                ctypes.c_void_p,  # int32_t* route_rail [n, 4]
                ctypes.c_void_p,  # int8_t* route_sign [n, 4]
                ctypes.c_void_p,  # int8_t* route_len
            ]
            dll.railnet_exhaustive_routes.restype = ctypes.c_int

        # 16-bit float patterns -> float64 through a table (the tied LM head's decode)
        if hasattr(dll, "railnet_u16_to_f64_lut"):
            dll.railnet_u16_to_f64_lut.argtypes = [
                ctypes.c_void_p,  # const uint16_t* src
                ctypes.c_int64,  # n
                ctypes.c_void_p,  # const double* lut [65536]
                ctypes.c_void_p,  # double* dst
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_u16_to_f64_lut.restype = ctypes.c_int

        # bit-packed route ids (absent from older libraries)
        if hasattr(dll, "railnet_unpack_route_ids"):
            dll.railnet_unpack_route_ids.argtypes = [
                ctypes.c_void_p,  # const uint8_t* packed
                ctypes.c_int64,  # nbytes
                ctypes.c_int32,  # width
                ctypes.c_int64,  # count
                ctypes.c_int32,  # out_bytes: 2, 4 or 8
                ctypes.c_void_p,  # out
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_unpack_route_ids.restype = ctypes.c_int

        # the LM head in a defined order (absent from older libraries)
        if hasattr(dll, "railnet_lm_head_fp64"):
            dll.railnet_lm_head_order_version.argtypes = []
            dll.railnet_lm_head_order_version.restype = ctypes.c_int
            dll.railnet_lm_head_fp64.argtypes = [
                ctypes.c_void_p,  # const uint16_t* rows [vocab, hidden]
                ctypes.c_int64,  # vocab
                ctypes.c_int64,  # hidden
                ctypes.c_int32,  # fmt: 0 bf16, 1 table
                ctypes.c_void_p,  # const double* table [65536] (fmt 1)
                ctypes.c_void_p,  # const double* h [hidden]
                ctypes.c_void_p,  # double* out [vocab]
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_lm_head_fp64.restype = ctypes.c_int
        if hasattr(dll, "railnet_lm_head_fp64_batch"):
            dll.railnet_lm_head_fp64_batch.argtypes = [
                ctypes.c_void_p,  # const uint16_t* rows [vocab, hidden]
                ctypes.c_int64,  # vocab
                ctypes.c_int64,  # hidden
                ctypes.c_int32,  # fmt: 0 bf16, 1 table
                ctypes.c_void_p,  # const double* table [65536] (fmt 1)
                ctypes.c_void_p,  # const double* h [n, hidden]
                ctypes.c_int64,  # n
                ctypes.c_void_p,  # double* out [n, vocab]
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_lm_head_fp64_batch.restype = ctypes.c_int
        # the host's float64 math in a defined order (absent from older libraries)
        if hasattr(dll, "railnet_host_math_version"):
            dll.railnet_host_math_version.argtypes = []
            dll.railnet_host_math_version.restype = ctypes.c_int
            for name in ("railnet_host_exp", "railnet_host_tanh"):
                fn = getattr(dll, name)
                fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]  # x, n, out
                fn.restype = ctypes.c_int
            if hasattr(dll, "railnet_host_softmax_rows"):
                dll.railnet_host_softmax_rows.argtypes = [
                    ctypes.c_void_p,  # const double* x
                    ctypes.c_int64,  # rows
                    ctypes.c_int64,  # n
                    ctypes.c_void_p,  # double* out
                ]
                dll.railnet_host_softmax_rows.restype = ctypes.c_int
            dll.railnet_host_gelu_tanh.argtypes = [
                ctypes.c_void_p,  # const double* x
                ctypes.c_void_p,  # const double* mul (or null)
                ctypes.c_int64,  # n
                ctypes.c_double,  # c = sqrt(2 / pi)
                ctypes.c_void_p,  # double* out
            ]
            dll.railnet_host_gelu_tanh.restype = ctypes.c_int
            for name in ("railnet_host_attn_scores", "railnet_host_attn_mix"):
                fn = getattr(dll, name)
                fn.argtypes = (
                    [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64] * 2  # a, b: data, strides
                    + [ctypes.c_int64] * 4  # groups, rows, keys, dim
                    + [ctypes.c_void_p]  # out
                )
                fn.restype = ctypes.c_int
        if hasattr(dll, "railnet_lm_head_q8_build"):
            dll.railnet_lm_head_q8_build.argtypes = [
                ctypes.c_void_p,  # const uint16_t* rows [vocab, hidden]
                ctypes.c_int64,  # vocab
                ctypes.c_int64,  # hidden
                ctypes.c_int32,  # fmt: 0 bf16, 1 table
                ctypes.c_void_p,  # const double* table [65536] (fmt 1)
                ctypes.c_void_p,  # int8_t* q [vocab, hidden]
                ctypes.c_void_p,  # double* scale [vocab]
                ctypes.c_void_p,  # double* resid [vocab]
                ctypes.c_void_p,  # double* norm [vocab]
                ctypes.c_void_p,  # double* l1 [vocab]
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_lm_head_q8_build.restype = ctypes.c_int
            dll.railnet_lm_head_q8_approx.argtypes = [
                ctypes.c_void_p,  # const int8_t* q [vocab, hidden]
                ctypes.c_void_p,  # const double* scale [vocab]
                ctypes.c_int64,  # vocab
                ctypes.c_int64,  # hidden
                ctypes.c_void_p,  # const int16_t* g [n, hidden]
                ctypes.c_void_p,  # const double* g_scale [n]
                ctypes.c_int64,  # n (<= 16)
                ctypes.c_void_p,  # double* out [n, vocab]
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_lm_head_q8_approx.restype = ctypes.c_int
        if hasattr(dll, "railnet_exact_linear_f32"):
            dll.railnet_exact_linear_f32.argtypes = [
                ctypes.c_void_p,  # const uint16_t* w [out, in]
                ctypes.c_int64,  # out_f
                ctypes.c_int64,  # in_f
                ctypes.c_void_p,  # const int64_t* q [in, tokens]
                ctypes.c_int64,  # tokens
                ctypes.c_void_p,  # const int32_t* sig [65536]
                ctypes.c_void_p,  # const int32_t* eeff [65536]
                ctypes.c_int32,  # e0
                ctypes.c_int32,  # span
                ctypes.c_void_p,  # uint32_t* out [tokens, out]
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_exact_linear_f32.restype = ctypes.c_int
        if hasattr(dll, "railnet_exact_linear_s128"):
            dll.railnet_exact_linear_s128.argtypes = [
                ctypes.c_void_p,  # const uint16_t* w [out, in]
                ctypes.c_int64,  # out_f
                ctypes.c_int64,  # in_f
                ctypes.c_void_p,  # const int64_t* q [in, tokens]
                ctypes.c_int64,  # tokens
                ctypes.c_void_p,  # const int32_t* sig [65536]
                ctypes.c_void_p,  # const int32_t* eeff [65536]
                ctypes.c_int32,  # e0
                ctypes.c_int32,  # span
                ctypes.c_void_p,  # uint32_t* out [tokens, out]
                ctypes.c_void_p,  # uint64_t* s_lo [tokens, out]
                ctypes.c_void_p,  # int64_t* s_hi [tokens, out]
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_exact_linear_s128.restype = ctypes.c_int
        if hasattr(dll, "railnet_freivalds_key"):
            dll.railnet_freivalds_key.argtypes = [
                ctypes.c_void_p,  # const uint16_t* w [out, in]
                ctypes.c_int64,  # out_f
                ctypes.c_int64,  # in_f
                ctypes.c_int32,  # mant
                ctypes.c_int32,  # expb
                ctypes.c_int32,  # e0
                ctypes.c_void_p,  # const int64_t* u [P, out]
                ctypes.c_void_p,  # const int64_t* primes [P]
                ctypes.c_int32,  # num_primes
                ctypes.c_void_p,  # int64_t* out_w [P, in]
                ctypes.c_void_p,  # uint64_t* l1_max [2]
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_freivalds_key.restype = ctypes.c_int
        if hasattr(dll, "railnet_receipt_sum_residues"):
            dll.railnet_receipt_sum_residues.argtypes = [
                ctypes.c_void_p,  # const uint64_t* s_lo [T, m]
                ctypes.c_void_p,  # const int64_t* s_hi [T, m]
                ctypes.c_int64,  # tokens
                ctypes.c_int64,  # m
                ctypes.c_void_p,  # const int64_t* u [P, m]
                ctypes.c_void_p,  # const int64_t* primes [P]
                ctypes.c_int32,  # num_primes
                ctypes.c_void_p,  # int64_t* out [P, T]
                ctypes.c_int32,  # num_threads
            ]
            dll.railnet_receipt_sum_residues.restype = ctypes.c_int
        if hasattr(dll, "railnet_s128_to_f32_bits"):
            dll.railnet_s128_to_f32_bits.argtypes = [
                ctypes.c_void_p,  # const uint64_t* s_lo
                ctypes.c_void_p,  # const int64_t* s_hi
                ctypes.c_int64,  # n
                ctypes.c_void_p,  # uint32_t* out
            ]
            dll.railnet_s128_to_f32_bits.restype = ctypes.c_int

        # railnet_linear_int8_w8a_float
        dll.railnet_linear_int8_w8a_float.argtypes = [
            ctypes.c_void_p,  # const float* x
            ctypes.c_void_p,  # const int32_t* route_ids
            ctypes.c_void_p,  # const int32_t* term_rail
            ctypes.c_void_p,  # const int8_t* term_sign
            ctypes.c_void_p,  # const int32_t* rails
            ctypes.c_void_p,  # float* y
            ctypes.c_float,  # float scale
            ctypes.c_int64,  # out_features
            ctypes.c_int64,  # in_features
            ctypes.c_int32,  # rail_count
            ctypes.c_int32,  # max_terms
            ctypes.c_int32,  # num_threads
        ]
        dll.railnet_linear_int8_w8a_float.restype = ctypes.c_int

        # railnet_linear_int8_w8a16
        dll.railnet_linear_int8_w8a16.argtypes = [
            ctypes.c_void_p,  # const int16_t* x
            ctypes.c_void_p,  # const int32_t* route_ids
            ctypes.c_void_p,  # const int32_t* term_rail
            ctypes.c_void_p,  # const int8_t* term_sign
            ctypes.c_void_p,  # const int32_t* rails
            ctypes.c_void_p,  # int32_t* y
            ctypes.c_int64,  # out_features
            ctypes.c_int64,  # in_features
            ctypes.c_int32,  # rail_count
            ctypes.c_int32,  # max_terms
            ctypes.c_int32,  # num_threads
        ]
        dll.railnet_linear_int8_w8a16.restype = ctypes.c_int

        _LOADED_LIB = dll
        return dll
    except Exception:
        return None
