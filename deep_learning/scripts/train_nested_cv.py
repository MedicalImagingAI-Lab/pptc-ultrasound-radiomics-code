from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dl_radiomics.reproducibility import write_json
from dl_radiomics.training import run_nested_cv, smoke_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict 5x5 nested CV for dual-region TN5000-initialized DL radiomics."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.json")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only fully validated outer-fold artifacts from an interrupted run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.smoke_test:
        result = smoke_test(config, args.device)
        path = PROJECT_ROOT / "smoke_test_report.json"
        write_json(path, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"Saved: {path}")
        return
    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output = run_nested_cv(config, run_name, args.device, resume=args.resume)
    print(f"Completed nested CV run: {output}")


if __name__ == "__main__":
    main()
