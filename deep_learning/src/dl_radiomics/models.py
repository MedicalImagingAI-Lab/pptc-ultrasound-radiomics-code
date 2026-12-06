from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


BACKBONE_SPECS: dict[str, dict[str, Any]] = {
    "resnet18": {
        "weight_file": "resnet18_tn5000_best.pth",
        "channels": 256,
        "stride": 16,
    },
    "convnextv2_tiny": {
        "weight_file": "convnextv2_tiny_tn5000_best.pth",
        "timm_name": "convnextv2_tiny.fcmae",
        "intermediate_index": 2,
        "channels": 384,
        "stride": 16,
    },
    "efficientnetv2_s": {
        "weight_file": "efficientnetv2_s_tn5000_best.pth",
        "timm_name": "tf_efficientnetv2_s.in21k_ft_in1k",
        "intermediate_index": 3,
        "channels": 160,
        "stride": 16,
    },
}


def _safe_load(path: Path) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state_dict at {path}")
    for possible_key in ("state_dict", "model_state_dict", "model"):
        if possible_key in state and isinstance(state[possible_key], dict):
            state = state[possible_key]
            break
    return {str(k).removeprefix("module."): v for k, v in state.items()}


class TN5000FeatureBackbone(nn.Module):
    """TN5000-initialized stride-16 feature map with limited fold-local unfreezing."""

    def __init__(self, name: str, weights_root: Path) -> None:
        super().__init__()
        if name not in BACKBONE_SPECS:
            raise ValueError(f"Unsupported backbone: {name}")
        self.name = name
        self.spec = BACKBONE_SPECS[name]
        weights_path = Path(weights_root) / self.spec["weight_file"]
        if not weights_path.exists():
            raise FileNotFoundError(weights_path)
        state = _safe_load(weights_path)

        if name == "resnet18":
            self.model = resnet18(weights=None, num_classes=2)
        else:
            self.model = timm.create_model(
                self.spec["timm_name"], pretrained=False, num_classes=2
            )
        incompatible = self.model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"TN5000 weights did not load exactly for {name}: {incompatible}"
            )
        self._freeze_then_unfreeze_last_used_stage()

    @property
    def out_channels(self) -> int:
        return int(self.spec["channels"])

    def _freeze_then_unfreeze_last_used_stage(self) -> None:
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        if self.name == "resnet18":
            modules = [self.model.layer3]
        elif self.name == "convnextv2_tiny":
            # Stage 2 contains nine ConvNeXt blocks; only the final two are
            # unfrozen to keep capacity appropriate for 205 development cases.
            modules = [self.model.stages[2].blocks[-2:]]
        else:
            # EfficientNetV2 stage 4 is also large; limit adaptation to its
            # final two blocks while earlier feature extraction stays fixed.
            modules = [self.model.blocks[4][-2:]]
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad = True

    def train(self, mode: bool = True) -> "TN5000FeatureBackbone":
        super().train(mode)
        # BatchNorm running statistics remain fixed for this small-sample setting.
        for module in self.model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.name == "resnet18":
            model = self.model
            x = model.conv1(x)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            return model.layer3(x)
        _, intermediate = self.model.forward_intermediates(
            x,
            indices=(int(self.spec["intermediate_index"]),),
            norm=False,
            stop_early=True,
            output_fmt="NCHW",
        )
        return intermediate[0]


class DualRegionMaskedPoolingModel(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        weights_root: Path,
        num_classes: int = 3,
        bottleneck_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = TN5000FeatureBackbone(backbone_name, weights_root)
        fused_dim = self.backbone.out_channels * 3
        self.projection = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(bottleneck_dim, num_classes)

    @staticmethod
    def _masked_average(feature_map: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = F.interpolate(mask.float(), size=feature_map.shape[-2:], mode="area")
        denominator = mask.sum(dim=(-2, -1)).clamp_min(1e-6)
        return (feature_map * mask).sum(dim=(-2, -1)) / denominator

    def forward(
        self,
        image: torch.Tensor,
        lesion_mask: torch.Tensor,
        peri_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        feature_map = self.backbone(image)
        lesion_vector = self._masked_average(feature_map, lesion_mask)
        peri_vector = self._masked_average(feature_map, peri_mask)
        fused = torch.cat(
            [lesion_vector, peri_vector, torch.abs(lesion_vector - peri_vector)], dim=1
        )
        embedding = self.projection(fused)
        logits = self.classifier(embedding)
        return {
            "logits": logits,
            "embedding": embedding,
            "lesion_vector": lesion_vector,
            "peri_vector": peri_vector,
        }

    def parameter_groups(
        self, backbone_learning_rate: float, head_learning_rate: float
    ) -> list[dict[str, object]]:
        backbone_parameters = [
            p for p in self.backbone.parameters() if p.requires_grad
        ]
        head_parameters = [
            *self.projection.parameters(),
            *self.classifier.parameters(),
        ]
        return [
            {"params": backbone_parameters, "lr": backbone_learning_rate},
            {"params": head_parameters, "lr": head_learning_rate},
        ]


def trainable_parameter_summary(model: nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_fraction": trainable / total if total else 0.0,
    }
