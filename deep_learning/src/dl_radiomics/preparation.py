from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class PreparedCase:
    ID: str
    source_nii_id: str
    cohort: str
    target: int
    center: int
    outer_fold: int | None
    original_width: int
    original_height: int
    spacing_x_mm: float
    spacing_y_mm: float
    bbox_x0: int
    bbox_y0: int
    bbox_x1: int
    bbox_y1: int
    crop_x0: int
    crop_y0: int
    crop_x1: int
    crop_y1: int
    square_side_px: int
    pad_left: int
    pad_top: int
    lesion_pixels_224: int
    peri1mm_pixels_224: int
    image_path: str
    lesion_mask_path: str
    peri1mm_mask_path: str
    image_sha256: str
    lesion_sha256: str
    peri1mm_sha256: str


def normalize_id(value: object) -> str:
    if pd.isna(value):
        raise ValueError("Encountered a missing patient ID.")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_2d(path: Path) -> tuple[sitk.Image, np.ndarray]:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D image after squeeze: {path}, got {array.shape}")
    return image, array


def _assert_same_geometry(reference: sitk.Image, other: sitk.Image, path: Path) -> None:
    if reference.GetSize() != other.GetSize():
        raise ValueError(f"Size mismatch for {path}: {other.GetSize()} vs {reference.GetSize()}")
    if not np.allclose(reference.GetSpacing(), other.GetSpacing(), rtol=0, atol=1e-6):
        raise ValueError(f"Spacing mismatch for {path}")
    if not np.allclose(reference.GetOrigin(), other.GetOrigin(), rtol=0, atol=1e-6):
        raise ValueError(f"Origin mismatch for {path}")
    if not np.allclose(reference.GetDirection(), other.GetDirection(), rtol=0, atol=1e-6):
        raise ValueError(f"Direction mismatch for {path}")


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("The union lesion/peritumoral mask is empty.")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _expanded_crop(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    margin_fraction: float,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    height, width = image_shape
    margin_x = int(math.ceil((x1 - x0) * margin_fraction))
    margin_y = int(math.ceil((y1 - y0) * margin_fraction))
    return (
        max(0, x0 - margin_x),
        max(0, y0 - margin_y),
        min(width, x1 + margin_x),
        min(height, y1 + margin_y),
    )


def _square_pad(array: np.ndarray, fill: int = 0) -> tuple[np.ndarray, int, int, int]:
    height, width = array.shape[:2]
    side = max(height, width)
    pad_left = (side - width) // 2
    pad_right = side - width - pad_left
    pad_top = (side - height) // 2
    pad_bottom = side - height - pad_top
    pad_spec = ((pad_top, pad_bottom), (pad_left, pad_right))
    if array.ndim == 3:
        pad_spec += ((0, 0),)
    padded = np.pad(array, pad_spec, mode="constant", constant_values=fill)
    return padded, side, pad_left, pad_top


def _to_uint8(image: np.ndarray) -> np.ndarray:
    finite = np.isfinite(image)
    if not finite.all():
        raise ValueError("Image contains NaN or infinite values.")
    if float(image.min()) < -1e-6 or float(image.max()) > 255.000001:
        raise ValueError(
            f"Expected preprocessed 0-255 intensities, got range {image.min()} to {image.max()}"
        )
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _save_overlay(image: np.ndarray, lesion: np.ndarray, peri: np.ndarray, path: Path) -> None:
    rgb = np.repeat(image[..., None], 3, axis=2)
    rgb[peri] = np.array([0, 180, 255], dtype=np.uint8)
    rgb[lesion] = np.array([255, 60, 40], dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, optimize=False)


def _load_cohorts(train_xlsx: Path, test_xlsx: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for cohort, path in (("development", train_xlsx), ("external_test", test_xlsx)):
        frame = pd.read_excel(path, usecols=["Case", "center", "target"])
        frame = frame.rename(columns={"Case": "ID"})
        frame["ID"] = frame["ID"].map(normalize_id)
        frame["cohort"] = cohort
        frames.append(frame[["ID", "cohort", "target", "center"]])
    data = pd.concat(frames, ignore_index=True)
    if data["ID"].duplicated().any():
        ids = data.loc[data["ID"].duplicated(keep=False), "ID"].tolist()
        raise ValueError(f"IDs overlap between cohorts or are duplicated: {ids[:10]}")
    return data.sort_values(["cohort", "ID"], kind="stable").reset_index(drop=True)


def _load_outer_folds(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path)
    required = {"ID", "target", "center", "outer_fold"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Outer split file is missing columns: {sorted(required - set(frame.columns))}")
    frame["ID"] = frame["ID"].map(normalize_id)
    return frame[list(required)].copy()


def _load_id_map(path: Path | None) -> dict[str, str]:
    """Return analysis-ID -> source-NIfTI-ID from the two-column mapping workbook."""
    if path is None:
        return {}
    frame = pd.read_excel(path)
    if frame.shape[1] < 2:
        raise ValueError(f"ID mapping workbook must contain at least two columns: {path}")
    source = frame.iloc[:, 0].map(normalize_id)
    analysis = frame.iloc[:, 1].map(normalize_id)
    if source.duplicated().any() or analysis.duplicated().any():
        raise ValueError(f"ID mapping must be one-to-one: {path}")
    return dict(zip(analysis, source))


def _copy_split_files(split_root: Path, output_root: Path) -> None:
    target = output_root / "splits"
    target.mkdir(parents=True, exist_ok=True)
    outer = split_root / "outer_fold_assignments.xlsx"
    shutil.copy2(outer, target / outer.name)
    inner_source = split_root / "inner_splits"
    inner_target = target / "inner_splits"
    inner_target.mkdir(exist_ok=True)
    for path in sorted(inner_source.glob("*.xlsx")):
        shutil.copy2(path, inner_target / path.name)


def prepare_dataset(
    nii_root: Path,
    train_xlsx: Path,
    test_xlsx: Path,
    split_root: Path,
    output_root: Path,
    id_map_xlsx: Path | None = None,
    image_size: int = 224,
    margin_fraction: float = 0.10,
    overwrite: bool = False,
) -> dict[str, object]:
    if output_root.exists() and any(output_root.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is non-empty: {output_root}. Use --overwrite only to regenerate."
        )
    output_root.mkdir(parents=True, exist_ok=True)
    for relative in ["images", "masks/lesion", "masks/peri1mm", "qc/overlays"]:
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    cohort = _load_cohorts(train_xlsx, test_xlsx)
    analysis_to_source = _load_id_map(id_map_xlsx)
    outer = _load_outer_folds(split_root / "outer_fold_assignments.xlsx")
    development = cohort[cohort["cohort"] == "development"]
    merged = development.merge(outer, on="ID", suffixes=("", "_split"), validate="one_to_one")
    if len(merged) != len(development):
        raise ValueError("Development IDs do not match the saved outer-fold assignment file.")
    for column in ["target", "center"]:
        if not (merged[column].astype(int) == merged[f"{column}_split"].astype(int)).all():
            raise ValueError(f"{column} differs between radiomics data and outer-fold assignments.")
    fold_map = dict(zip(outer["ID"], outer["outer_fold"].astype(int)))

    results: list[PreparedCase] = []
    for row in cohort.itertuples(index=False):
        case_id = str(row.ID)
        source_id = analysis_to_source.get(case_id, case_id)
        image_path = nii_root / "images" / f"{source_id}.nii.gz"
        lesion_path = nii_root / "masks" / "lesion" / f"{source_id}.nii.gz"
        peri_path = nii_root / "masks" / "peritumoral_0_1mm" / f"{source_id}.nii.gz"
        for path in (image_path, lesion_path, peri_path):
            if not path.exists():
                raise FileNotFoundError(path)

        image_itk, image = _read_2d(image_path)
        lesion_itk, lesion = _read_2d(lesion_path)
        peri_itk, peri = _read_2d(peri_path)
        _assert_same_geometry(image_itk, lesion_itk, lesion_path)
        _assert_same_geometry(image_itk, peri_itk, peri_path)

        image_u8 = _to_uint8(image)
        lesion_b = lesion > 0.5
        peri_b = peri > 0.5
        if not lesion_b.any() or not peri_b.any():
            raise ValueError(f"Empty lesion or peri1mm mask for ID {case_id}")
        if np.logical_and(lesion_b, peri_b).any():
            raise ValueError(f"Lesion and peri1mm masks overlap for ID {case_id}")

        union = lesion_b | peri_b
        bbox = _bbox(union)
        crop = _expanded_crop(bbox, image_u8.shape, margin_fraction)
        x0, y0, x1, y1 = crop
        image_crop = image_u8[y0:y1, x0:x1]
        lesion_crop = lesion_b[y0:y1, x0:x1].astype(np.uint8) * 255
        peri_crop = peri_b[y0:y1, x0:x1].astype(np.uint8) * 255

        image_square, side, pad_left, pad_top = _square_pad(image_crop)
        lesion_square, _, _, _ = _square_pad(lesion_crop)
        peri_square, _, _, _ = _square_pad(peri_crop)

        image_224 = np.asarray(
            Image.fromarray(image_square, mode="L").resize(
                (image_size, image_size), resample=Image.Resampling.BILINEAR
            )
        )
        lesion_224 = np.asarray(
            Image.fromarray(lesion_square, mode="L").resize(
                (image_size, image_size), resample=Image.Resampling.NEAREST
            )
        ) > 127
        peri_224 = np.asarray(
            Image.fromarray(peri_square, mode="L").resize(
                (image_size, image_size), resample=Image.Resampling.NEAREST
            )
        ) > 127
        if not lesion_224.any() or not peri_224.any():
            raise ValueError(f"A mask became empty after resizing for ID {case_id}")

        out_image = output_root / "images" / f"{case_id}.png"
        out_lesion = output_root / "masks" / "lesion" / f"{case_id}.png"
        out_peri = output_root / "masks" / "peri1mm" / f"{case_id}.png"
        Image.fromarray(np.repeat(image_224[..., None], 3, axis=2), mode="RGB").save(
            out_image, optimize=False
        )
        Image.fromarray(lesion_224.astype(np.uint8) * 255, mode="L").save(
            out_lesion, optimize=False
        )
        Image.fromarray(peri_224.astype(np.uint8) * 255, mode="L").save(
            out_peri, optimize=False
        )
        _save_overlay(
            image_224,
            lesion_224,
            peri_224,
            output_root / "qc" / "overlays" / f"{case_id}.png",
        )

        spacing = image_itk.GetSpacing()
        results.append(
            PreparedCase(
                ID=case_id,
                source_nii_id=source_id,
                cohort=str(row.cohort),
                target=int(row.target),
                center=int(row.center),
                outer_fold=fold_map.get(case_id),
                original_width=int(image_u8.shape[1]),
                original_height=int(image_u8.shape[0]),
                spacing_x_mm=float(spacing[0]),
                spacing_y_mm=float(spacing[1]),
                bbox_x0=bbox[0],
                bbox_y0=bbox[1],
                bbox_x1=bbox[2],
                bbox_y1=bbox[3],
                crop_x0=x0,
                crop_y0=y0,
                crop_x1=x1,
                crop_y1=y1,
                square_side_px=side,
                pad_left=pad_left,
                pad_top=pad_top,
                lesion_pixels_224=int(lesion_224.sum()),
                peri1mm_pixels_224=int(peri_224.sum()),
                image_path=out_image.relative_to(output_root).as_posix(),
                lesion_mask_path=out_lesion.relative_to(output_root).as_posix(),
                peri1mm_mask_path=out_peri.relative_to(output_root).as_posix(),
                image_sha256=_sha256(out_image),
                lesion_sha256=_sha256(out_lesion),
                peri1mm_sha256=_sha256(out_peri),
            )
        )

    manifest = pd.DataFrame([asdict(x) for x in results])
    manifest.to_csv(output_root / "manifest.csv", index=False, encoding="utf-8-sig")
    _copy_split_files(split_root, output_root)
    for split_path in [
        output_root / "splits" / "outer_fold_assignments.xlsx",
        *(output_root / "splits" / "inner_splits").glob("*.xlsx"),
    ]:
        split_frame = pd.read_excel(split_path)
        split_frame.to_csv(split_path.with_suffix(".csv"), index=False, encoding="utf-8-sig")

    summary: dict[str, object] = {
        "image_size": image_size,
        "margin_fraction_each_side": margin_fraction,
        "intensity_handling": "input NIfTI values verified within 0-255, rounded and clipped; no cohort-level fitting",
        "resize": "bilinear for image; nearest-neighbor for binary masks",
        "normalization_during_training": "ImageNet mean/std after optional fold-local augmentation",
        "total_cases": int(len(manifest)),
        "development_cases": int((manifest["cohort"] == "development").sum()),
        "external_test_cases": int((manifest["cohort"] == "external_test").sum()),
        "target_counts_development": {
            str(k): int(v)
            for k, v in manifest.loc[manifest.cohort == "development", "target"]
            .value_counts()
            .sort_index()
            .items()
        },
        "target_counts_external_test": {
            str(k): int(v)
            for k, v in manifest.loc[manifest.cohort == "external_test", "target"]
            .value_counts()
            .sort_index()
            .items()
        },
        "mask_overlap_cases": 0,
        "empty_mask_cases": 0,
        "mapped_id_cases": int(sum(case_id != analysis_to_source.get(case_id, case_id) for case_id in cohort["ID"])),
        "id_mapping_workbook": str(id_map_xlsx) if id_map_xlsx is not None else None,
    }
    (output_root / "qc" / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
