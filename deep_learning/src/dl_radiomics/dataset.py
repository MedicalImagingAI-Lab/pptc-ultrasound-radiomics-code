from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SynchronizedAugment:
    """Apply identical spatial transforms to image and both masks."""

    def __init__(self, config: dict[str, float | bool]) -> None:
        self.config = config

    def __call__(
        self, image: Image.Image, lesion: Image.Image, peri: Image.Image
    ) -> tuple[Image.Image, Image.Image, Image.Image]:
        if not bool(self.config.get("enabled", True)):
            return image, lesion, peri

        flip_probability = float(self.config.get("horizontal_flip_probability", 0.0))
        if random.random() < flip_probability:
            image = TF.hflip(image)
            lesion = TF.hflip(lesion)
            peri = TF.hflip(peri)

        degrees = float(self.config.get("rotation_degrees", 0.0))
        translate_fraction = float(self.config.get("translate_fraction", 0.0))
        scale_min = float(self.config.get("scale_min", 1.0))
        scale_max = float(self.config.get("scale_max", 1.0))
        width, height = image.size
        angle = random.uniform(-degrees, degrees)
        translate = (
            int(round(random.uniform(-translate_fraction, translate_fraction) * width)),
            int(round(random.uniform(-translate_fraction, translate_fraction) * height)),
        )
        scale = random.uniform(scale_min, scale_max)
        image = TF.affine(
            image,
            angle=angle,
            translate=translate,
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=0,
        )
        lesion = TF.affine(
            lesion,
            angle=angle,
            translate=translate,
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.NEAREST,
            fill=0,
        )
        peri = TF.affine(
            peri,
            angle=angle,
            translate=translate,
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.NEAREST,
            fill=0,
        )

        brightness = float(self.config.get("brightness", 0.0))
        contrast = float(self.config.get("contrast", 0.0))
        if brightness > 0:
            image = TF.adjust_brightness(image, random.uniform(1 - brightness, 1 + brightness))
        if contrast > 0:
            image = TF.adjust_contrast(image, random.uniform(1 - contrast, 1 + contrast))
        return image, lesion, peri


class DualRegionDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        input_root: Path,
        augment_config: dict[str, float | bool] | None = None,
    ) -> None:
        required = {
            "ID",
            "target",
            "image_path",
            "lesion_mask_path",
            "peri1mm_mask_path",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Manifest subset is missing columns: {sorted(missing)}")
        self.frame = frame.reset_index(drop=True).copy()
        self.input_root = Path(input_root)
        self.augment = SynchronizedAugment(augment_config) if augment_config else None

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.frame.iloc[index]
        image = Image.open(self.input_root / row["image_path"]).convert("RGB")
        lesion = Image.open(self.input_root / row["lesion_mask_path"]).convert("L")
        peri = Image.open(self.input_root / row["peri1mm_mask_path"]).convert("L")
        if self.augment is not None:
            image, lesion, peri = self.augment(image, lesion, peri)

        image_tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        lesion_tensor = (TF.pil_to_tensor(lesion).float() > 127).float()
        peri_tensor = (TF.pil_to_tensor(peri).float() > 127).float()
        if lesion_tensor.sum() == 0 or peri_tensor.sum() == 0:
            raise RuntimeError(f"Augmentation removed a mask for ID {row['ID']}")
        return {
            "ID": str(row["ID"]),
            "image": image_tensor,
            "lesion_mask": lesion_tensor,
            "peri_mask": peri_tensor,
            "target": torch.tensor(int(row["target"]), dtype=torch.long),
        }
