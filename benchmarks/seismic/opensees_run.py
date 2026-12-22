"""Run a single frame history in a fresh OpenSeesPy interpreter for comparison."""

import argparse
import json
import time
from pathlib import Path

from reference import build, ops, transient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--algorithm", choices=["Newton", "ModifiedNewton"], default="Newton")
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--system", choices=["UmfPack", "SuperLU"], default="UmfPack")
    parser.add_argument("--numberer", choices=["RCM", "Plain"], default="RCM")
    args = parser.parse_args()
    if args.threads is not None:
        if args.threads < 1:
            parser.error("threads must be positive")
        ops.setNumThreads(args.threads)
        if ops.getNumThreads() != args.threads:
            raise RuntimeError("OpenSees did not accept the requested thread count")
    model = json.loads(args.model.read_bytes())
    (case,) = json.loads(args.suite.read_bytes())["cases"]
    if case["kind"] != "history" or case["input"].get("subdivisions", 1) != 1:
        raise ValueError("one history without subdivisions required")
    if args.max_iterations < 1:
        raise ValueError("max iterations must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    timing = {}
    try:
        start = time.perf_counter()
        tags = build(model, system=args.system, numberer=args.numberer)
        timing["model_s"] = time.perf_counter() - start
        start = time.perf_counter()
        cpu_start = time.process_time()
        response = transient(
            model,
            tags,
            case["input"],
            algorithm=args.algorithm,
            max_iterations=args.max_iterations,
            timing=timing,
            system=args.system,
            numberer=args.numberer,
        )
        timing["history_cpu_s"] = time.process_time() - cpu_start
        timing["history_s"] = time.perf_counter() - start
        result = {
            "id": case["id"],
            "opensees": ops.version(),
            "algorithm": args.algorithm,
            "system": args.system,
            "numberer": args.numberer,
            "threads": ops.getNumThreads(),
            "max_iterations": args.max_iterations,
            "timing": timing,
            "response": response,
        }
        (args.out / "case-0000.json").write_text(json.dumps(result, allow_nan=False))
    finally:
        ops.wipe()


if __name__ == "__main__":
    main()
