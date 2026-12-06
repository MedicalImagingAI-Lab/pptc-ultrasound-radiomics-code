"""Checkpoint loading and deterministic evaluation utilities."""

import hashlib
import random
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_model(checkpoint_path: Path, backbone: str, weights_root: Path, device: torch.device):
    from dl_radiomics.models import DualRegionMaskedPoolingModel

    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")
    if str(payload.get("backbone")) != backbone:
        raise ValueError(f"Checkpoint backbone mismatch: {checkpoint_path}")
    model = DualRegionMaskedPoolingModel(
        backbone_name=backbone,
        weights_root=weights_root,
        num_classes=len(payload["class_labels"]),
        bottleneck_dim=int(payload["bottleneck_dim"]),
        dropout=0.0,
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    return model
