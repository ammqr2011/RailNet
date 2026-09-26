try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import argparse
import json
from pathlib import Path

from .inventory import create_inventory
from .encoder import encode_model
from .verifier import verify_model
from .check_artifact import check_artifact


def build_parser():
    parser = argparse.ArgumentParser(
        prog="railnet-super-rail",
        description="RailNet Super Rail lossless model encoder",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inventory = sub.add_parser("inventory")
    p_inventory.add_argument("--input", required=True, type=Path)
    p_inventory.add_argument("--output", required=True, type=Path)

    p_encode = sub.add_parser("encode")
    p_encode.add_argument("--input", required=True, type=Path)
    p_encode.add_argument("--output", required=True, type=Path)
    p_encode.add_argument("--block-elements", type=int, default=65536)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--input", required=True, type=Path)
    p_verify.add_argument("--encoded", required=True, type=Path)

    p_check = sub.add_parser("check", help="hizli artifact butunluk kontrolu (decode yok)")
    p_check.add_argument("--input", required=True, type=Path)
    p_check.add_argument("--encoded", required=True, type=Path)

    return parser


def main():
    args = build_parser().parse_args()

    if args.command == "inventory":
        result = create_inventory(args.input, args.output)
        print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
        try:
            print(f"Inventory yazildi: {args.output}")
        except UnicodeEncodeError:
            print(f"Inventory yazildi: {args.output}".encode("ascii", "replace").decode("ascii"))

    elif args.command == "encode":
        if args.block_elements <= 0:
            raise ValueError("--block-elements must be positive")
        encode_model(args.input, args.output, args.block_elements)

    elif args.command == "verify":
        ok = verify_model(args.input, args.encoded)
        raise SystemExit(0 if ok else 1)

    elif args.command == "check":
        result = check_artifact(args.input, args.encoded)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
