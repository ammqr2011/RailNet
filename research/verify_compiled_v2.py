"""A second, independent compile of Gemma3 1B, checked end to end.

compiled_v2 is a fresh `railnet compile` of the checkpoint with the current compiler (rails
learned again, not migrated from the first artifact). This checks the packed .rnmodel made
from it the way the first artifact was checked:

1. every section hash of the file (RnModelFile(verify=True));
2. every weight's rail sum equals the checkpoint weight exactly (research/route_value_exactness.py);
3. the rail forward pass against the dense reference: logit bits and per-layer hidden states.

The per-weight BF16 decode check is `railnet verify-source compiled_v2` (run separately).

    python research/verify_compiled_v2.py --rnmodel compiled_v2.rnmodel --model model_data/model.safetensors
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rnmodel", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument(
        "--verify-source-json",
        default=None,
        help="a `railnet verify-source --out` report to include",
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "compiled_v2_verification.json"))
    args = ap.parse_args()

    from railnet.artifacts.rnmodel import RnModelFile
    from railnet.runtime.transformer import RailNetModel
    from railnet.verification import verify_forward

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "rnmodel_bytes": Path(args.rnmodel).stat().st_size,
    }
    t0 = time.perf_counter()
    f = RnModelFile(args.rnmodel, verify=True)
    report["sections_verified"] = len(f.header["sections"])
    report["section_check_s"] = round(time.perf_counter() - t0, 1)
    print("sections:", report["sections_verified"], flush=True)

    tmp = Path(args.out).with_suffix(".routes.json")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "research" / "route_value_exactness.py"),
            "--rnmodel",
            args.rnmodel,
            "--model",
            args.model,
            "--json-out",
            str(tmp),
        ],
        check=True,
    )
    routes = json.loads(tmp.read_text(encoding="utf-8"))
    tmp.unlink()
    report["route_sums"] = {
        k: routes[k]
        for k in ("weights", "route_sum_differs_from_weight", "exact_in_real_arithmetic")
    }

    m = RailNetModel.load(args.rnmodel, source_model=args.model)
    m.lean = True
    ids = list(m.get_tokenizer().encode(args.prompt).ids)
    t0 = time.perf_counter()
    fwd = verify_forward(m, ids, per_layer=True)
    report["forward"] = {
        k: fwd.get(k)
        for k in ("vocab", "logit_bf16_mismatch", "logits_exact", "all_layers_exact", "verdict")
    }
    report["forward"]["prompt"] = args.prompt
    report["forward"]["seconds"] = round(time.perf_counter() - t0, 1)
    if args.verify_source_json:
        vs = json.loads(Path(args.verify_source_json).read_text(encoding="utf-8"))
        report["verify_source"] = {
            k: vs.get(k)
            for k in ("tensors_checked", "tensors_failed", "weights_checked", "bf16_bit_mismatches")
        }
    report["verdict"] = (
        "PASS"
        if (
            report["route_sums"]["exact_in_real_arithmetic"]
            and report["forward"]["logits_exact"]
            and report["forward"]["all_layers_exact"]
        )
        else "FAIL"
    )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
