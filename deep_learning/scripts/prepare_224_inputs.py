from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dl_radiomics.preparation import prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create deterministic 224x224 lesion+peri1mm dual-mask inputs."
    )
    parser.add_argument(
        "--nii-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--radiomics-data-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--radiomics-run-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--id-map-xlsx",
        type=Path,
        required=True,
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--margin-fraction", type=float, default=0.10)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_dataset(
        nii_root=args.nii_root,
        train_xlsx=args.radiomics_data_root / "train.xlsx",
        test_xlsx=args.radiomics_data_root / "test.xlsx",
        split_root=args.radiomics_run_root / "parameters",
        output_root=args.output_root,
        id_map_xlsx=args.id_map_xlsx,
        image_size=args.image_size,
        margin_fraction=args.margin_fraction,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
