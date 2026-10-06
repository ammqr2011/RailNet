"""Unit tests for the railnet CLI argument parsing and dispatch.

These check that flags on the command line actually reach the underlying
Python API with the right values -- the specific class of bug found and
fixed in this project twice (RailNetModel.load had no --backend/--precision
exposed at all; compile_model's mixed_precision was implemented and tested
but unreachable from `railnet compile`). Regressions here would silently
strand a working feature behind an unusable CLI again.
"""

from __future__ import annotations

import json

import pytest

from railnet.cli import build_parser


def _parse(argv):
    return build_parser().parse_args(argv)


def test_compile_defaults():
    args = _parse(["compile", "model.safetensors"])
    assert args.dtype == "auto"  # the checkpoint's own float format
    assert args.rails == 256  # railnet/compiler/compiler.py: DEFAULT_RAILS
    assert args.terms == 3  # DEFAULT_MAX_TERMS
    assert args.out == "compiled"
    assert args.resume is False
    assert args.mixed_precision is False


def test_compile_mixed_precision_flag_threads_through(monkeypatch, tmp_path):
    captured = {}

    def fake_compile_model(path, **kwargs):
        captured.update(kwargs)
        captured["path"] = path
        return {"verdict": "PASS", "pass_count": 1, "fail_count": 0}

    import railnet.compiler.model as compiler_model_mod

    monkeypatch.setattr(compiler_model_mod, "compile_model", fake_compile_model)

    from railnet.cli import cmd_compile

    args = _parse(
        [
            "compile",
            "model.safetensors",
            "--out",
            str(tmp_path),
            "--mixed-precision",
        ]
    )
    cmd_compile(args)

    assert captured["mixed_precision"] is True
    assert captured["path"] == "model.safetensors"


def test_compile_without_flag_defaults_to_false(monkeypatch, tmp_path):
    captured = {}

    def fake_compile_model(path, **kwargs):
        captured.update(kwargs)
        return {"verdict": "PASS", "pass_count": 1, "fail_count": 0}

    import railnet.compiler.model as compiler_model_mod

    monkeypatch.setattr(compiler_model_mod, "compile_model", fake_compile_model)

    from railnet.cli import cmd_compile

    args = _parse(["compile", "model.safetensors", "--out", str(tmp_path)])
    cmd_compile(args)

    assert captured["mixed_precision"] is False


def test_run_and_generate_default_backend_and_precision():
    """The default is the EXACT path: auto + fp64, where every backend is
    bit-identical to the numpy reference (tests/unit/test_exact_backends.py).
    fp32 is the fast, non-exact SIMD path and must stay opt-in."""
    args = _parse(["run", "compiled"])
    assert args.backend == "auto"
    assert args.precision == "fp64"

    args = _parse(["generate", "compiled", "--prompt", "hi"])
    assert args.backend == "auto"
    assert args.precision == "fp64"

    assert _parse(["run", "compiled", "--precision", "fp32"]).precision == "fp32"


def test_run_backend_and_precision_flags_thread_through(monkeypatch, capsys):
    captured = {}

    class FakeModel:
        def forward(self, tokens):
            import numpy as np

            return np.zeros(8, dtype=np.float64)

    def fake_load(artifact_path, device=None, backend="auto", precision="fp64", verify=True):
        captured["backend"] = backend
        captured["precision"] = precision
        captured["verify"] = verify
        return FakeModel()

    import railnet.runtime.transformer as transformer_mod

    monkeypatch.setattr(transformer_mod.RailNetModel, "load", staticmethod(fake_load))

    from railnet.cli import cmd_run

    args = _parse(["run", "compiled", "--backend", "cpp", "--precision", "fp64"])
    cmd_run(args)

    assert captured["backend"] == "cpp"
    assert captured["precision"] == "fp64"
    assert captured["verify"] is True  # an .rnmodel is verified unless --no-verify

    out = json.loads(capsys.readouterr().out)
    assert out["vocab"] == 8


def test_generate_backend_and_precision_flags_thread_through(monkeypatch, capsys):
    captured = {}

    class FakeModel:
        def generate(self, prompt, max_new_tokens=32):
            return {"tokens": [1, 2, 3], "text": "ok"}

    def fake_load(artifact_path, device=None, backend="auto", precision="fp64", verify=True):
        captured["backend"] = backend
        captured["precision"] = precision
        captured["verify"] = verify
        return FakeModel()

    import railnet.runtime.transformer as transformer_mod

    monkeypatch.setattr(transformer_mod.RailNetModel, "load", staticmethod(fake_load))

    from railnet.cli import cmd_generate

    args = _parse(
        ["generate", "compiled", "--prompt", "hi", "--backend", "numpy", "--precision", "fp64"]
    )
    cmd_generate(args)

    assert captured["backend"] == "numpy"
    assert captured["precision"] == "fp64"
    assert captured["verify"] is True

    out = json.loads(capsys.readouterr().out)
    assert out["text"] == "ok"

    cmd_generate(_parse(["generate", "compiled", "--prompt", "hi", "--no-verify"]))
    assert captured["verify"] is False


@pytest.mark.parametrize(
    "argv",
    [
        ["inspect", "path"],
        ["compile", "path"],
        ["verify", "path"],
        ["run", "path"],
        ["generate", "path"],
        ["benchmark"],
        ["cost", "path"],
        ["artifact", "sub", "path"],
    ],
)
def test_all_subcommands_parse_without_error(argv):
    args = _parse(argv)
    assert args.func is not None


def test_migrate_defaults_and_flags():
    args = _parse(["migrate", "compiled"])
    assert args.path == "compiled"
    assert args.dry_run is False
    assert args.no_source_check is False
    assert args.source is None

    args = _parse(["migrate", "compiled", "--dry-run", "--source", "m.safetensors"])
    assert args.dry_run is True
    assert args.source == "m.safetensors"


def test_migrate_flags_thread_through_to_the_api(monkeypatch):
    captured = {}

    def fake_migrate(path, **kwargs):
        captured.update(kwargs)
        captured["path"] = path
        return {"ok": True, "migrated": 0, "per_tensor": {}}

    import railnet.artifacts.migrate as migrate_mod

    monkeypatch.setattr(migrate_mod, "migrate_compiled_dir", fake_migrate)
    from railnet.cli import cmd_migrate

    cmd_migrate(_parse(["migrate", "compiled", "--dry-run", "--source", "m.st", "--quiet"]))

    assert captured["path"] == "compiled"
    assert captured["dry_run"] is True
    assert captured["source_model"] == "m.st"
    assert captured["check_source"] is True
    assert captured["verbose"] is False


def test_verify_source_flags_thread_through_to_the_api(monkeypatch, tmp_path):
    captured = {}

    def fake_verify(path, source, **kwargs):
        captured.update(kwargs)
        captured["path"] = path
        captured["source"] = source
        return {"ok": True, "bf16_bit_mismatches": 0, "per_tensor": {"t": {"ok": True}}}

    import railnet.verification.source as source_mod

    monkeypatch.setattr(source_mod, "verify_against_source", fake_verify)
    from railnet.cli import cmd_verify_source

    out = tmp_path / "report.json"
    rc = cmd_verify_source(
        _parse(["verify-source", "compiled", "--source", "m.st", "--out", str(out)])
    )

    assert rc == 0
    assert captured["path"] == "compiled"
    assert captured["source"] == "m.st"
    assert captured["verbose"] is True
    # the full per-tensor detail goes to the file, not to stdout
    assert json.loads(out.read_text())["per_tensor"] == {"t": {"ok": True}}


def test_verify_source_returns_nonzero_when_verification_fails(monkeypatch):
    import railnet.verification.source as source_mod

    monkeypatch.setattr(
        source_mod,
        "verify_against_source",
        lambda path, source, **kw: {"ok": False, "bf16_bit_mismatches": 7},
    )
    from railnet.cli import cmd_verify_source

    assert cmd_verify_source(_parse(["verify-source", "compiled"])) == 1


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], "best"), (["--exact-stop", "first"], "first"), (["--exact-stop", "off"], False)],
)
def test_compile_exact_stop_flag_threads_through(monkeypatch, argv, expected):
    captured = {}

    def fake_compile_model(path, **kwargs):
        captured.update(kwargs)
        return {"verdict": "PASS", "pass_count": 1, "fail_count": 0}

    import railnet.compiler.model as compiler_model_mod

    monkeypatch.setattr(compiler_model_mod, "compile_model", fake_compile_model)
    from railnet.cli import cmd_compile

    cmd_compile(_parse(["compile", "m.safetensors", *argv]))
    assert captured["exact_stop"] == expected


def test_compile_refine_iters_flag_threads_through(monkeypatch):
    captured = {}

    def fake_compile_model(path, **kwargs):
        captured.update(kwargs)
        return {"verdict": "PASS", "pass_count": 1, "fail_count": 0}

    import railnet.compiler.model as compiler_model_mod

    monkeypatch.setattr(compiler_model_mod, "compile_model", fake_compile_model)
    from railnet.cli import cmd_compile

    cmd_compile(_parse(["compile", "m.safetensors"]))
    assert captured["refine_iters"] is None  # library default (64) applies
    cmd_compile(_parse(["compile", "m.safetensors", "--refine-iters", "16"]))
    assert captured["refine_iters"] == 16


def test_generate_sampling_flags_thread_through(monkeypatch, capsys):
    captured = {}

    class FakeModel:
        def generate(self, prompt, max_new_tokens=32, **sampling):
            captured.update(sampling)
            return {"tokens": [1], "text": "ok"}

    import railnet.runtime.transformer as transformer_mod

    monkeypatch.setattr(
        transformer_mod.RailNetModel, "load", staticmethod(lambda *a, **k: FakeModel())
    )
    from railnet.cli import cmd_generate

    cmd_generate(_parse(["generate", "compiled", "--prompt", "hi"]))
    assert captured == {}  # greedy: no sampling arguments
    cmd_generate(
        _parse(["generate", "compiled", "--temperature", "0.7", "--top-k", "40", "--seed", "3"])
    )
    assert captured == {"temperature": 0.7, "top_k": 40, "top_p": 1.0, "seed": 3}
    with pytest.raises(SystemExit):
        cmd_generate(_parse(["generate", "compiled", "--top-k", "40"]))
    with pytest.raises(SystemExit):
        cmd_generate(_parse(["generate", "compiled", "--temperature", "1", "--draft", "2"]))
    capsys.readouterr()


def test_cache_reports_and_clears(tmp_path, monkeypatch, capsys):
    from railnet.cli import cmd_cache

    root = tmp_path / "cache"
    (root / "plans" / "v").mkdir(parents=True)
    (root / "plans" / "v" / "a.words.npy").write_bytes(b"x" * 2048)
    (root / "parsed").mkdir()
    (root / "parsed" / "b.npz").write_bytes(b"y" * 10)
    monkeypatch.setenv("RAILNET_CACHE_DIR", str(root))
    cmd_cache(_parse(["cache"]))
    out = json.loads(capsys.readouterr().out)
    assert out["parts"]["plans"]["files"] == 1 and out["parts"]["parsed"]["files"] == 1
    cmd_cache(_parse(["cache", "--clear", "plans"]))
    out = json.loads(capsys.readouterr().out)
    assert out["cleared"] == ["plans"] and out["parts"]["plans"]["files"] == 0
    assert out["parts"]["parsed"]["files"] == 1
    cmd_cache(_parse(["cache", "--clear"]))
    out = json.loads(capsys.readouterr().out)
    assert out["total_mb"] == 0 and not (root / "parsed").exists()
