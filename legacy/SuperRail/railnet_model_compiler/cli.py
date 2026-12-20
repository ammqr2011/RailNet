import argparse
import json
from pathlib import Path
from .compiler import compile_model


def build_parser():
    p = argparse.ArgumentParser(
        prog="railnet-model-compiler", description="RailNet Model Compiler v0.1 (Model IR)"
    )
    p.add_argument("--input", required=True, type=Path, help="model_data dir (config.json)")
    p.add_argument("--inventory", required=True, type=Path)
    p.add_argument("--artifact", required=False, type=Path, default=None)
    p.add_argument("--output", required=True, type=Path)
    return p


def main():
    a = build_parser().parse_args()
    res = compile_model(a.input, a.inventory, a.artifact, a.output)
    print(json.dumps({k: v for k, v in res.items() if k != "arch"}, indent=2, ensure_ascii=False))
    print(f"IR yazildi: {a.output}")


if __name__ == "__main__":
    main()
