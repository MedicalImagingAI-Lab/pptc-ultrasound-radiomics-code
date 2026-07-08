#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor

logging.getLogger("radiomics").setLevel(logging.ERROR)


def align_mask_to_image(image: sitk.Image, mask: sitk.Image) -> sitk.Image:
    same_grid = (
        mask.GetSize() == image.GetSize()
        and np.allclose(mask.GetSpacing(), image.GetSpacing())
        and np.allclose(mask.GetOrigin(), image.GetOrigin())
        and np.allclose(mask.GetDirection(), image.GetDirection())
    )
    if same_grid:
        return mask
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(image)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(mask)


def binarize_mask(mask_u8: sitk.Image, label: int = 1) -> sitk.Image:
    arr = sitk.GetArrayFromImage(mask_u8).astype(np.uint8)
    arr = (arr == label).astype(np.uint8)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(mask_u8)
    return out


def roi_pixel_count(mask_u8: sitk.Image) -> int:
    return int(np.sum(sitk.GetArrayFromImage(mask_u8) == 1))


def safe_case_id(filename: str) -> str:
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    if filename.endswith(".nii"):
        return filename[:-4]
    return os.path.splitext(filename)[0]


def crop_to_mask_2d(image: sitk.Image, mask: sitk.Image, margin_px: int = 15):
    mask_arr = sitk.GetArrayFromImage(mask)
    ys, xs = np.where(mask_arr > 0)
    if len(xs) == 0:
        raise ValueError("Empty mask after binarization.")

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    x0 = max(0, x0 - margin_px)
    y0 = max(0, y0 - margin_px)
    x1 = min(mask.GetSize()[0] - 1, x1 + margin_px)
    y1 = min(mask.GetSize()[1] - 1, y1 + margin_px)

    roi_index = (x0, y0)
    roi_size = (x1 - x0 + 1, y1 - y0 + 1)
    return sitk.RegionOfInterest(image, roi_size, roi_index), sitk.RegionOfInterest(mask, roi_size, roi_index)


def percentile_clip_and_rescale_0_255(img: sitk.Image, clip_pct=(1, 99)) -> sitk.Image:
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    lo, hi = np.percentile(arr, clip_pct)
    if hi <= lo + 1e-8:
        out = np.zeros_like(arr, dtype=np.uint8)
    else:
        arr = np.clip(arr, lo, hi)
        arr = (arr - lo) / (hi - lo)
        out = (arr * 255.0).round().clip(0, 255).astype(np.uint8)
    out_img = sitk.GetImageFromArray(out)
    out_img.CopyInformation(img)
    return out_img


def make_extractor(args) -> featureextractor.RadiomicsFeatureExtractor:
    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.disableAllFeatures()
    for feature_class in ["shape2D", "firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]:
        extractor.enableFeatureClassByName(feature_class)
    extractor.enableImageTypes(Original={}, Wavelet={}, LoG={"sigma": args.log_sigma})

    settings = {
        "label": args.label,
        "binWidth": float(args.bin_width),
        "normalize": False,
        "normalizeScale": 1,
        "preCrop": False,
        "interpolator": sitk.sitkLinear,
        "padDistance": 2,
        "removeOutliers": None,
        "additionalInfo": False,
        "force2D": True,
        "distances": [1],
    }
    settings["resampledPixelSpacing"] = [float(args.spacing[0]), float(args.spacing[1])] if args.resample else None
    extractor.settings.update(settings)
    return extractor


def summarize_feature_counts(df: pd.DataFrame) -> dict:
    feature_cols = [c for c in df.columns if c not in ("Case", "ROI_n")]
    classes = ["shape2D", "firstorder", "glcm", "gldm", "glrlm", "glszm", "ngtdm"]
    counts = {name: sum(f"_{name}_" in col for col in feature_cols) for name in classes}
    counts["total"] = sum(counts.values())
    return counts


def extract_features(args) -> pd.DataFrame:
    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)
    files = sorted([p.name for p in image_dir.iterdir() if p.name.endswith((".nii", ".nii.gz"))])
    extractor = make_extractor(args)

    rows = []
    failures = []
    for filename in files:
        image_path = image_dir / filename
        mask_path = mask_dir / filename
        if not mask_path.exists():
            failures.append((filename, "mask not found"))
            continue
        try:
            image = sitk.ReadImage(str(image_path))
            mask = sitk.Cast(sitk.ReadImage(str(mask_path)), sitk.sitkUInt8)
            if image.GetDimension() != 2 or mask.GetDimension() != 2:
                raise ValueError(f"Expected true 2D images. Got image dim={image.GetDimension()}, mask dim={mask.GetDimension()}.")

            mask = binarize_mask(align_mask_to_image(image, mask), args.label)
            roi_n = roi_pixel_count(mask)
            image, mask = crop_to_mask_2d(image, mask, margin_px=args.crop_margin_px)
            if args.rescale_to_255:
                image = percentile_clip_and_rescale_0_255(image, clip_pct=tuple(args.clip_pct))

            features = extractor.execute(image, mask)
            features = {k: v for k, v in features.items() if not k.startswith("diagnostics_")}
            features["Case"] = safe_case_id(filename)
            features["ROI_n"] = roi_n
            rows.append(features)
        except Exception as exc:
            failures.append((filename, str(exc)))

    df = pd.DataFrame(rows)
    if not df.empty and "Case" in df.columns:
        df = df[["Case"] + [c for c in df.columns if c != "Case"]]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(args.output, index=False)

    print(f"Done. success={len(df)} failed={len(failures)} output={args.output}")
    print(summarize_feature_counts(df))
    if failures:
        failure_path = Path(args.output).with_suffix(".failures.csv")
        pd.DataFrame(failures, columns=["case", "reason"]).to_csv(failure_path, index=False)
        print(f"Failures saved to {failure_path}")
    return df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract 2D PyRadiomics features from paired NIfTI images and masks.")
    parser.add_argument("--image-dir", required=True, help="Directory containing .nii or .nii.gz images.")
    parser.add_argument("--mask-dir", required=True, help="Directory containing masks with filenames matching the images.")
    parser.add_argument("--output", required=True, help="Output Excel feature matrix path.")
    parser.add_argument("--label", type=int, default=1, help="Mask label used as ROI.")
    parser.add_argument("--bin-width", type=float, default=16.0, help="Fixed bin width for gray-level discretization.")
    parser.add_argument("--log-sigma", type=float, nargs="+", default=[1.0, 2.0, 3.0], help="LoG sigma values.")
    parser.add_argument("--resample", action="store_true", help="Enable in-plane resampling.")
    parser.add_argument("--spacing", type=float, nargs=2, default=[1.0, 1.0], help="Target x y spacing when --resample is used.")
    parser.add_argument("--crop-margin-px", type=int, default=15, help="Pixel margin added around the mask bounding box.")
    parser.add_argument("--clip-pct", type=float, nargs=2, default=[1.0, 99.0], help="Percentile clipping range before 0-255 rescaling.")
    parser.add_argument("--rescale-to-255", action="store_true", help="Apply percentile clipping and 0-255 local rescaling.")
    return parser


if __name__ == "__main__":
    extract_features(build_arg_parser().parse_args())
